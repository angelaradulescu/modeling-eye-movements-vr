from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import tensorflow as tf
# from exact import solve
import inspect
from metamdp import *
import os

## TF set-up:
# https://towardsdatascience.com/introduction-to-tf-agents-a-library-for-reinforcement-learning-in-tensorflow-68ab9add6ad6

from tf_agents.environments import utils
from tf_agents.agents.ppo import ppo_agent
from tf_agents.agents.reinforce import reinforce_agent
from tf_agents.environments import py_environment
from tf_agents.environments import tf_py_environment
from tf_agents.networks import actor_distribution_network
from tf_agents.networks import value_network
from tf_agents.replay_buffers import tf_uniform_replay_buffer
from tf_agents.utils import common
from tf_agents.trajectories import trajectory
from tf_agents.trajectories import time_step as ts
from tf_agents.specs import array_spec
from tf_agents.networks import normal_projection_network
from tf_agents.policies import policy_saver

#for testing
from tf_agents.utils import nest_utils
from tf_agents.specs import distribution_spec
from tf_agents.agents.ppo import ppo_utils

tf.compat.v1.enable_v2_behavior()

def get_future_rewards(environment,state,reward,greedy_policy,collect_policy,optimal_policy):
    """
    Computes expected future rewards recursively from a given starting state in an environment,
    under the policy given by greedy_policy. Can also print the optimal action or distribution
    over actions for the collection policy (currently commented out).
    """
    action = greedy_policy.action(ts.transition(environment.pyenv._envs[0]._encode_state_as_tensor(state), reward=reward, discount=1.0)).action.numpy()
    #distribution = collect_policy.distribution(ts.transition(environment.pyenv._envs[0]._encode_state_as_tensor(state), reward=reward, discount=1.0)).action.prob(range(3)).numpy()
    #print(state,distribution,action,optimal_policy(state))
    possible_steps = environment.pyenv._envs[0].env.possible_steps(state,environment.pyenv._envs[0]._decode_action_from_tensor(action)[0])
    return np.sum([r+p*get_future_rewards(environment,s,r,greedy_policy,collect_policy,optimal_policy) if not is_terminal else r for p,(s,r,is_terminal,_) in possible_steps]) #this is essentially Bellman's equation

def compute_avg_return_exact(environment, policy,greedy_policy,collect_policy,optimal_policy):
    """
    Computes expected future rewards from a the starting state of a given environment under the greedy policy.
    This computation is exact, and relies on the decision tree to be relatively small
    """
    time_step = environment.reset() #this restarts the environment
    return get_future_rewards(environment,environment.pyenv._envs[0].env._state,0.0,greedy_policy,collect_policy,optimal_policy)

def compute_avg_return(environment, policy, num_episodes=10):
    """
    Estimates expected future rewards from a the starting state of a given environment under a policy
    by simulating episodes and averaging empirical rewards
    """
    total_return = 0.0
    total_length = 0
    for _ in range(num_episodes):

        time_step = environment.reset()
        episode_return = 0.0

        while not time_step.is_last():
            action_step = policy.action(time_step)
            time_step = environment.step(action_step.action)
            episode_return += time_step.reward
            total_length += 1

        total_return += episode_return

    avg_return = total_return / num_episodes
    return avg_return.numpy()[0],total_length/num_episodes

def collect_episode(replay_buffer, environment, policy, num_episodes,verbose):
    """
    Simulates a number of epsiodes in the environment with the given policy and
    adds all steps (not episodes) to the replay buffer.
    """
    episode_counter = 0
    environment.reset()

    while episode_counter < num_episodes:
        time_step = environment.current_time_step()
        action_step = policy.action(time_step)
        next_time_step = environment.step(action_step.action)
        traj = trajectory.from_transition(time_step, action_step, next_time_step)

        # Add trajectory to the replay buffer
        replay_buffer.add_batch(traj)

        if traj.is_boundary():
            episode_counter += 1 #Do not need to manually reset here because environment.step() does that
            if verbose:
                print(episode_counter)

def load_ppo_agent(train_env,actor_fc_layers,value_fc_layers,preprocessing_layers,preprocessing_combiner,learning_rate,learning_rate_decay,num_epochs):
    """
    Function which creates a tensorflow agent for a given environment with specified parameters, which uses the 
    proximal policy optimization (PPO) algorithm for training. 
    actor_fc_layers: tuple of integers, indicating the number of units in intermediate layers of the actor network. All layers are Keras Dense layers
    actor_fc_layers: same for value network
    preprocessing_layers: already-contructed layers of the preprocessing networks, which converts observations to tensors. Needed when the observation spec is either a list or dictionary
    preprocessing_combiner: combiner for the preprocessing networks, typically by concatenation. 
    learning_rate: learning rate, recommended value 0.001 or less
    num_epochs: number of training epochs which the agent executes per batch of collected episodes. 
    
    For more details on PPO, see the documentation of tf_agents: https://github.com/tensorflow/agents/tree/master/tf_agents
    or the paper: https://arxiv.org/abs/1707.06347
    """

    train_step_counter = tf.compat.v2.Variable(0) #this creates a counter that starts at 0
    
    decayed_lr = tf.compat.v1.train.exponential_decay(learning_rate,train_step_counter, 10000,learning_rate_decay, staircase=True)
    optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=decayed_lr) #using Adam, a learning rule which uses only first-order gradients but incorporates momentum to become approximately second-order 
    


    actor_net = actor_distribution_network.ActorDistributionNetwork(
        train_env.observation_spec(),
        train_env.action_spec(),
        preprocessing_combiner=preprocessing_combiner,
        preprocessing_layers=preprocessing_layers,
        fc_layer_params=actor_fc_layers,
    )
    
    object_bias = 25*np.exp(-0.5*(np.arange(train_env._action_spec[0].maximum+1))) #bias towards high-posterior objects
    terminate_bias = [1,0] #bias towards not terminating
    
    for i,a in enumerate(train_env.action_spec()):
        if a.name=='fixated_object':
            actor_net._projection_networks[i]._projection_layer.bias_initializer = tf.compat.v1.constant_initializer(object_bias.astype(np.float32))
        if a.name=='terminate':
            actor_net._projection_networks[i]._projection_layer.bias_initializer = tf.compat.v1.constant_initializer(terminate_bias)
    
    value_net = value_network.ValueNetwork(
        train_env.observation_spec(),
        preprocessing_combiner=preprocessing_combiner,
        preprocessing_layers=preprocessing_layers,
        fc_layer_params=value_fc_layers
    )

    tf_agent = ppo_agent.PPOAgent(
        train_env.time_step_spec(),
        train_env.action_spec(),
        optimizer=optimizer,
        actor_net=actor_net,
        value_net=value_net,
        num_epochs=num_epochs,
        train_step_counter=train_step_counter,
        normalize_rewards=False, #This is crucial to avoid the agent geting stuck
        normalize_observations=False, #same
        discount_factor=1.0,
    )

    tf_agent.initialize() #This is necessary to create variables for the networks
    return tf_agent

def test_environment(py_env,observe_action,terminate_action):
    """
    Helper function which tests out a metamdp environment. If this runs without crashing, it
    is likely that the environment does not contain egregious bugs, at least the inputs/outputs 
    are likely to match the required action and observation specs. Of course, the transition logic of the 
    environment may still be messed up.
    """
    print('ObservationSpec:',py_env.observation_spec())
    print('ActionSpec:',py_env.action_spec())
    
    time_step = py_env.reset()
    cumulative_reward = time_step.reward
    print(cumulative_reward)

    for a in [observe_action]*10+[terminate_action]:
        time_step = py_env.step(a)
        cumulative_reward += time_step.reward
        print(cumulative_reward)
    #these lines compute the reward on a single episode where the agent takes an `observe' action 10 times, then terminates
    
    print('Final Reward = ', cumulative_reward)
    utils.validate_py_environment(py_env)
    #this is a validation function provided by tf_agents, which does something similar to the code above but also checks 
    #for spec mismatches more explicitly

def load_reinforce_agent(train_env,actor_fc_layers,preprocessing_layers,
                                                            preprocessing_combiner,learning_rate,num_epochs):
    """
    Creates a REINFORCE agent, using the same inputs as load_ppo_agent. Note that the reinforce algorithm is pure policy gradient and does not have an critic (i.e., value) network. 
    """

    optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate)
    train_step_counter = tf.compat.v2.Variable(0)

    actor_net = actor_distribution_network.ActorDistributionNetwork(
        train_env.observation_spec(),
        train_env.action_spec(),
        fc_layer_params=actor_fc_layers,
        preprocessing_layers=preprocessing_layers,
        preprocessing_combiner=preprocessing_combiner
    )

    tf_agent = reinforce_agent.ReinforceAgent(
        train_env.time_step_spec(),
        train_env.action_spec(),
        actor_network=actor_net,
        optimizer=optimizer,
        normalize_returns=False,
        train_step_counter=train_step_counter)

    tf_agent.initialize()
    return tf_agent

def train_agent(tf_agent,train_env,eval_env,maximum_episodes,episodes_per_batch,epochs_per_batch,log_interval,
                eval_interval,policy_checkpoint_interval,replay_buffer_capacity,num_eval_episodes,num_eval_final,direc,verbose=False):

    """
    Main training function, which optimizes an agent in a given metamdp environment
    inputs:
    tf_agent: either a REINFORCE or PPO agent, as created by load_reinforce_agent or load_ppo_agent. 
    Note that train_agent does not require num_epochs or actor/value/preprocessing layers as arguments, since 
    they are implicitly provided through tf_agent
    train_env: environment in which the agent will collect episodes to train on
    eval_env: environment in which the agent will collect episodes to monitor its performance (i.e., learning curve). It is apparently good practice to separate these environments even though they are both instances of the same object with the same settings. 
    Note that both train_env and eval_env should not be a MetaMDPEnv, but instead a tf_py_environment.TFPyEnvironment(), 
    which is a function that tf_agents provided to convert actions/observations in a gym environment to tensors. 
    returns, losses: arrays to which the return and loss will be appended at regular intervals. Generally I train with returns = [] and losses = []
    collect_episodes_per_iteration: number of episodes to collect per training iteration. Note that the algorithm will train on this data for multiple epochs.
    log_interval: how often the training algorithm should report the training loss. Note that this interval should be provided in training steps, which increments by num_epochs after each call to tf_agent.train(). Therefore, log_interval should be an integer multiple of num_epochs. 
    eval_interval: same for evaluation of expected returns. 
    policy_checkpoint_interval: same for regular dumps of the policy parameters
    replay_buffer_capacity: size if the buffer that train_agent stores episodes in. Note that the size is measured in steps, not episodes. For example, if replay_buffer_capacity is 1000 and each episode is 10 steps, this buffer will store 100 episodes. 
    num_eval_episodes: number of episodes to collect when evaluating the expected return. More episodes imply more accurate estimates but also take more time
    direc: directory in which output will be saved. If the directory does not exist, it will be created
    verbose: flag which controls the amount of output, default False
    """

    if not os.path.exists(direc):
        os.mkdir(direc)
        
    with open(os.path.join(direc,'results.txt'),'w',buffering=1) as f: #buffering=1 causes the file to be flushed after every line
        print("arguments",inspect.getargvalues(inspect.currentframe()),file=f) # this logs all argument values the log file f
        print("params",train_env._env.envs[0].m.params,file=f)

        replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
            data_spec=tf_agent.collect_data_spec,
            batch_size=train_env.batch_size,
            max_length=replay_buffer_capacity
        )
        #initializing the replay buffer
        
        if policy_checkpoint_interval > 0:
            policy_checkpointer = common.Checkpointer(
                ckpt_dir=os.path.join(direc, 'policies/'),
                policy=tf_agent.collect_policy)
            saved_model = policy_saver.PolicySaver(
                tf_agent.collect_policy)
        #initializing the objects needed to create regular dumps of the policy parameters

        tf_agent.train = common.function(tf_agent.train)
        
        # Set the training step counter to 0
        tf_agent.train_step_counter.assign(0)
        
        episodes_collected = 0
        episodes_for_next_log = log_interval
        episodes_for_next_eval = eval_interval
        episodes_for_next_checkpoint = policy_checkpoint_interval
        
        while episodes_collected < maximum_episodes:
            # Collect a few episodes using collect_policy and save to the replay buffer.
            if verbose:
                print("collecting " + str(episodes_per_batch) + " episodes", flush=True)
            collect_episode(replay_buffer, train_env, tf_agent.collect_policy, episodes_per_batch,verbose)
            episodes_collected += episodes_per_batch
            
            trajectories = replay_buffer.gather_all()
            # Use data from the buffer and update the agent's network.
            
            step = tf_agent.train_step_counter.numpy()
                
            if eval_interval > 0 and episodes_collected >= episodes_for_next_eval:
                avg_return,avg_length = compute_avg_return(eval_env, tf_agent.collect_policy, num_eval_episodes)
                m = 'episodes = {0}, step = {1}, Average Collection Return = {2}'.format(episodes_collected, step, avg_return)
                print(m)
                print(m,file=f)
                m = 'episodes = {0}, step = {1}, Average Collection Length = {2}'.format(episodes_collected, step, avg_length)
                print(m)
                print(m,file=f)
                episodes_for_next_eval += eval_interval
                #log the average return and the average episode length (that is, the average number of observations that the agent takes before terminating
                
            if policy_checkpoint_interval > 0 and episodes_collected >= episodes_for_next_checkpoint:
                    policy_checkpointer.save(global_step=step)
                    saved_model_path = os.path.join(direc, 'policies/policy_' + ('%d' % episodes_collected).zfill(9))
                    saved_model.save(saved_model_path)
                    episodes_for_next_checkpoint += policy_checkpoint_interval

            if verbose:
                print("training")
            train_loss = tf_agent.train(experience=trajectories)
            #clear the buffer
            replay_buffer.clear()
            
            if log_interval > 0 and episodes_collected >= episodes_for_next_log:
                m = 'episodes = {0}, step = {1}, loss = {2}'.format(episodes_collected, step, train_loss.loss)
                print(m)
                print(m,file=f)
                episodes_for_next_log += log_interval
                
        final_return, final_length = compute_avg_return(eval_env, tf_agent.collect_policy, num_eval_final)

        return tf_agent, final_return, final_length

def convert_action_to_py_env(actions, env):
    """
    Utility function for converting from TF actions to fixation coordinates. 
    """
    
    flat_actions = [tf.identity(x) for x in tf.nest.flatten(actions)]
    unbatched_actions = nest_utils.unbatch_nested_array(flat_actions)
    actions, fixation_coords = env._decode_action_from_tensor(unbatched_actions)

    return actions, fixation_coords

class MetaMDPEnv(py_environment.PyEnvironment):
    """
    Wrapper environment written around MetaMDP which can serve as a tensorflow/gym environment
    """

    def __init__(self,m,allowed_actions):
        
        self.allowed_actions = allowed_actions
        self._action_spec = []
        if 'fixate' in self.allowed_actions:
            self._action_spec += [array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=m.No-1, name='fixated_object')]
        if 'terminate' in self.allowed_actions:
            self._action_spec += [array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=1, name='terminate')]

        #self._action_spec = [array_spec.BoundedArraySpec(shape=(2,1), minimum = -1.0, maximum = 1.0, dtype=np.float32, name='fixation_coords'),
        #                     array_spec.BoundedArraySpec(shape=(m.Nf,1), minimum = -1.0, maximum = 1.0, dtype=np.float32, name='gf'),
        #                     array_spec.BoundedArraySpec(shape=(1,1), dtype=np.int32, minimum=0, maximum=1, name='terminate')]
        #self._action_spec = [array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=m.No-1, name='fixated_object'),
        #                     array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=1, name='terminate')]        
        self._observation_spec = {'F' : array_spec.ArraySpec(shape=(m.No*m.Nf,), dtype=np.float32, name='F'),
                                    'J' : array_spec.BoundedArraySpec(shape=(m.No*m.Nf,), dtype=np.float32, minimum=0.0, name='J'),
                                    'ftarget' : array_spec.ArraySpec(shape=(m.Nf,), dtype=np.float32, name='ftarget'),
                                    'object_locs': array_spec.BoundedArraySpec(shape=(3*m.No,), dtype=np.float32, minimum=-1.0, maximum=1.0, name='object_locs'),
                                    'posterior' : array_spec.BoundedArraySpec(shape=(m.No,), dtype=np.float32, minimum=0.0, maximum=1.0, name='posterior')
                                    #even though the posterior is a deterministic function of F, J and ftarget, we pass it to allow agents to learn faster
                                    #'cost_params' : array_spec.BoundedArraySpec(shape=(2,), dtype=np.float32, minimum=0.0, maximum=1.0, name='cost_params'),
                                    }
        self.m = m
        #self.screen_size = np.array([8192,4096])
        self._reset()

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def _reset(self):
        
        self._latent = self.m.get_latent()
        self._state = self.m.get_initial_state()
        self._episode_ended = False
        self._incurred_penalties = 0
        self.m.set_cost_params()
        return ts.restart(self._encode_state_as_tensor())

    def _encode_state_as_tensor(self):

        if self._state.is_terminal:

            return {'F' : np.zeros(shape=self._observation_spec['F'].shape,dtype=np.float32),
                    'J' : np.zeros(shape=self._observation_spec['J'].shape,dtype=np.float32),
                    'ftarget' : np.zeros(shape=self._observation_spec['ftarget'].shape,dtype=np.float32),
                    'object_locs' : np.zeros(shape=self._observation_spec['object_locs'].shape,dtype=np.float32),
                    'posterior' : np.zeros(shape=self._observation_spec['posterior'].shape,dtype=np.float32)
                    #'cost_params' : np.zeros(shape=self._observation_spec['cost_params'].shape,dtype=np.float32)
                    }
        posterior = get_posterior_itrue(self._state,self._latent,self.m)
        self.ind = np.argsort(posterior)[::-1]

        return {'F' : self._state.F[self.ind,:].flatten().astype(np.float32),
                'J' : self._state.J[self.ind,:].flatten().astype(np.float32),
                'ftarget' : self._latent.ftarget.astype(np.float32),
                'object_locs': self._latent.object_locs[self.ind,:].flatten().astype(np.float32),
                'posterior' : posterior[self.ind].astype(np.float32)
                #'cost_params' : self.m.cost_params.astype(np.float32)
            }
        
    def _decode_action_from_tensor(self,a):

        posterior = get_posterior_itrue(self._state,self._latent,self.m)
        
        action = 0
        terminate = np.max(posterior)>=0.99
        
        for i,spec in enumerate(self._action_spec):
            if spec.name == 'fixated_object':
                action = a[i]
            if spec.name == 'terminate':
                terminate = a[i]

        if action >=0 and action <= self.m.No:
            fixated_object = self.ind[action]
            fixation_coords = self._latent.object_locs[fixated_object,:]
            go = self.m.scale_go*np.exp((np.sum(self._latent.object_locs*fixation_coords[None,:], axis=1)-1)*200) # N.B.: the mask constant is hard coded at 200.
            # go = 10*np.exp((np.sum(self._latent.object_locs*fixation_coords[None,:], axis=1)-1)*200)
            #go = 10*np.exp(-np.sum(((self._latent.object_locs-fixation_coords[None,:])/150)**2, axis=1))
            gf = np.ones(self.m.Nf) 

            #if a[0]>=0 and a[0]<self.m.No:

            #fixation_coords = self.screen_size*(np.tanh(np.array(a[0][:,0]))/2+1/2)
            
            # go=0.9*np.tanh(np.array(a[0][:,0]))+1.0
            # go[np.where(go < 10e-3)[0]] = 0
            # Todo: check that this is consistent with eccentricity-dependent 
            # precision in Angela's version, or change to inner product between 3d rays
            # Make sigma a parameter.

            # gf=0.9*np.tanh(np.array(a[1][:,0]))+1.0 
            # gf=9*np.tanh(np.array(a[1][:,0]))+10 
            # Even though we have specified in the action_spec that both a[0] and a[1] 
            # have to be vectors with each element bounded between -1 and 1, the library 
            # has some bugs that make it ignore those bounds. Therefore, we convert here 
            # to actions which are within an acceptable interval. 
            # This is a hack but it was necessary to make things work :(
            
            #terminate=(a[2][0,0]==1)
            #print(fixation_coords,np.round(np.sort(go)[-5:],1))
        else:
            print("Out of bounds error: action=",a)
            go = np.ones(self.m.No)
            gf = np.ones(self.m.Nf)
        if any(np.isnan(go)) or any(np.isnan(gf)) or any(go<0.0) or any(gf<0.0):
            print("Out of bounds error: action=",a)
        return Action(go,gf,terminate), fixation_coords

    def _step(self, action):

        if self._episode_ended:
            # The last action ended the episode. Ignore the current action and start
            # a new episode.
            return self.reset()
        
        a, _ = self._decode_action_from_tensor(action)
        # Make sure episodes don't go on forever.
        self._state,reward = self.m.transition(self._state,a,self._latent,self._incurred_penalties)
        if self._state.is_terminal:
            self._episode_ended = True
        else:
            self._incurred_penalties -=reward

        if self._episode_ended:
            return ts.termination(self._encode_state_as_tensor(), reward=reward)
        else:
            return ts.transition(self._encode_state_as_tensor(), reward=reward, discount=1.0)

def load_environment(params,allowed_actions):

    return MetaMDPEnv(MetaMDP(params),allowed_actions)

