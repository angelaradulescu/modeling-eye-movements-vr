
# This library implements "baseline" agents to be compared with the metaMDP
# in the visual search in VR experiment. Since much of the architecture of the models 
# is the same, we re-use the MetaMDP agent class.
#
# Authors: Angela Radulescu

import numpy as np
import sys
# from sklearn.metrics.pairwise import euclidean_distances
from scipy.special import logsumexp
import os

sys.path.append(os.getcwd())

# import visual_search_preproc
from metamdp import *
# from metamdpfunctions import *

def run_ideal_observer_agent(environment, N, thresh, first_object_bias=None, verbose=True):

    """
    Simulates a number of epsiodes in the environment with the baseline policy.
    Updated 4/12/2022 to match test_baseline_reward_bvo.py and optimize_ideal_searcher.
    
    """
    
    # reset environment
    environment.reset()
    time_step = environment.current_time_step()
    num_episodes = 0

    # hardcode rt constant
    mean_rt_human = 4.547748306644576       # get from empirical RT distribution
    mean_n_fix_model = 12.392698412698413   # get by running the model many times -- this number is specific to the cost parameters, so we will need to do this "fitting" post hoc to compute RT
    k = mean_rt_human / mean_n_fix_model

    # initialize simulation output 
    returns = []
    state_all = []
    posterior_all = []
    fixated_all = []
    rts_all = []
    scanpaths = []

    # initialize episode variables
    reward = 0
    rt = 0
    terminate = False               
    episode_length = 0
    state = []
    posteriors = []
    fixated_objects = []
    scanpath = []
    
    while len(returns) < N: # check for how many simulations we ran

        if terminate is not True: # check for termination
            
            # retrieve state
            state.append(environment.envs[0]._state.F)
            
            # retrieve fixated object identity and location based on unsorted posterior
            
            # this can happen if incurred_penalties > 1
            if environment.envs[0]._state.F is not None:
                
                # get posterior
                posterior = get_posterior_itrue(environment.envs[0]._state, environment.envs[0]._latent, environment.envs[0].m)
                posteriors.append(posterior)

                # get identity
                fixated_object = np.where(posterior == np.amax(posterior))[0][0]
                fixated_objects.append(fixated_object)

                # get pixel location
                latent = environment.envs[0].m.get_latent()
                scanpath.append(latent.object_locs_pixels[fixated_object])

        
        # check if we're at the beginning of the episode
        if episode_length: 

            # fixate based on sorted posterior
            if np.max(time_step.observation['posterior']) < thresh:
                action = [0,0]
                rt = rt + k
            else:
                action = [0,1]
                terminate = True

        else: 

            # on first timestep, bias to specific object
            if first_object_bias:
                action = [first_object_bias,0]
                rt = rt + k
            else: 
                action = [0,0]
                rt = rt + k
        
        # increment timestep
        time_step = environment.step(action)  
        episode_length += 1
        reward += time_step.reward

        # check if we've finished the episode
        if time_step.is_first():

            returns.append(reward.numpy()[0])
            rts_all.append(rt)
            state_all.append(state)
            posterior_all.append(posteriors)
            fixated_all.append(fixated_objects)
            scanpaths.append(np.vstack(scanpath))

            # reset episode variables
            reward = 0
            rt = 0
            terminate = False
            episode_length = 0
            state = []
            posteriors = []
            fixated_objects = []
            scanpath = []
    
    returns = np.array(returns)
    avg = returns.mean()
    sem = returns.std() / np.sqrt(N)

    sim_output = {'returns': returns,
                  'rts': rts_all,
                  'state': state_all,
                  'posterior': posterior_all,
                  'scanpaths': scanpaths,
                  'object_fixations': fixated_all}

    if verbose:
        print(f'{thresh:.6f} -> {avg:.6f} ± {sem:.6f}')
    
    return sim_output

def run_tdrl_agent(agent_py, sim_params):
    
    """ TD-Learning agent which learns Q-Values over the space of possible objects
    and implements a softmax choice rule to determine the next object to fixate. 
    Attention is uniform across all features. """
    
    ## Set initial agent state. 
    latent = agent_py.get_latent()
    value = np.zeros(agent_py.No)
    center_coords = np.array([8192/2, 4096/2])
        
    ## Initialize containers for internal variables.
    scanpath = []
    value_all = []
    go_all = []
    fixated_all = []
    po_all = []
   
    ## Main loop.
    for t in np.arange(sim_params['n_steps']):

        value_all.append(value)
        
        ## Compute probability of fixating on an object using softmax. 
        po = softmax(value, sim_params['beta'])
        po_all.append(po)
        
        ## Choose object to fixate.
        if t == 0:
            # Implements a center bias when starting out. 
            ocb = np.exp(-np.sum(((latent.object_locs-center_coords)/500)**2, axis=1))
            ocb[latent.Nvalid:] = 0
            ocb[np.where(latent.occluded)[0]] = 0
            ocb = ocb/np.sum(ocb) 
            fixated_object = np.random.choice(np.arange(latent.Nvalid),p=ocb[np.arange(latent.Nvalid)])
        else: 
            # Choose based on softmax weights.
            o = 1 
            while o == 1:
                fixated_object = np.random.choice(np.arange(agent_py.No),p=po)
                o = latent.occluded[fixated_object]
            fixated_all.append(fixated_object)
        
        ## Record fixation coordinates.
        fixation_coords = latent.object_locs[fixated_object]
        scanpath.append(fixation_coords)
  
        ## Compute attention to objects.
        go = np.exp(-np.sum(((latent.object_locs-fixation_coords[None,:])/sim_params['sigma_object'])**2, axis=1))
        # Invalid objects are not attended.
        go[latent.Nvalid:] = 0        
        go = go/np.sum(go)
        go_all.append(go)
        
        ## Update value. 
        # Reward is inversely proportional to perceptual distance.  
        D = np.diagonal(euclidean_distances(latent.Ftrue, np.tile(latent.ftarget, (agent_py.No, 1)))) + sim_params['k']
        R = np.multiply(1/D,go)
        # Delta rule.
        value = value + sim_params['eta']*(R-value)
        # Value of occluded objects is always 0.
        value[np.where(latent.occluded)[0]] = 0
        # print(value)
        
    scanpath = np.vstack(scanpath)
    
    sim_output = {'scanpath': scanpath,
                  'go': go_all,
                  'po': po_all,
                  'value': value_all,
                  'fixated_object': fixated_all}
    
    return sim_output

def run_saliency_agent(S_density, n_steps):
    
    """ Saliency agent which gets as input a saliency map in the form of a 2D density 
    generated with DeepGaze II, and generates fixation locations with those probabilities. """
    
    scanpath = []
    
    for t in np.arange(n_steps): 
        x, y = np.shape(S_density[0, :, :, 0])
        location = np.random.choice(np.arange(x*y),p=S_density.flatten()) 
        inds = np.unravel_index(np.arange(x*y), (x,y))
        fixation_coords = np.array([inds[1][location], inds[0][location]]) 
        scanpath.append(fixation_coords)
        
    scanpath = np.vstack(scanpath)
    
    return scanpath

def softmax(v, beta):
    """ Softmax action selection for an arbitrary number of actions with values v.
        Ref. on logsumexp: https://blog.feedly.com/tricks-of-the-trade-logsumexp/
        Parameters
        ----------
        v: array, float
            Array of action values.
        Returns
        -------
        p_c: array, float bounded between 0 and 1
            Probability distribution over actions
        a: int 
            Chosen action.
    """

    ## Convert values to choice probabilities. 
    v_b = beta * v;
    p_c = np.exp(v_b - logsumexp(v_b));

    return p_c

