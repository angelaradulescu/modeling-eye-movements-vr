from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf
import numpy as np
import sys
import os
from datetime import datetime

from tf_agents.environments import utils
from tf_agents.distributions.utils import SquashToSpecNormal
from tf_agents.environments import tf_py_environment
from metamdp import *
from metamdp_functions import *

from argparse import ArgumentParser

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


def train_model(cost, direc='out', feature_space_direc='.', agent_id=None, 
                fixed_scene=0, scene=None, train=True, verbose=False,
                num_value_units=113, num_value_layers=3, num_actor_units=113, num_actor_layers=3,
                learning_rate=1e-4, learning_rate_decay=0.95, replay_buffer_capacity=1000,
                maximum_episodes=10000000, episodes_per_batch=25, epochs_per_batch=25, 
                log_interval=1000, eval_interval=1000, num_eval_episodes=100, policy_checkpoint_interval=250000,
                num_eval_final=10000, method='PPO',allowed_actions=['fixate','terminate']):
    """
    Main training wrapper. 

    Parameters
    ----------
    cost: float
    direc: str
        Output directory for results. 
    feature_space_direc: str
        Directory for .csv files.
    agent_id: int 
        Unique identifyer for this agent. 
    fixed_scene: bool
        If this is 0, the environment will randomly pick a scene and target. 
        Otherwise, it will look for the "scene" argument and generate an environment 
        for that scene with a random target.
    scene: int 
        If provided and if fixed_scene is not 0, it will generate an environment for 
        this scene in the experiment.
    train: bool
        Flag for whether we actually want to train the model. Can be used when we just want
        to initialize the agent and environment.
    verbose: bool
        Should we print anything?

    remaining learning parameters documented below...
    """
    maybe_print = print if verbose else lambda *args, **kwargs: None
    assert train

    if agent_id in (None, ''):
        agent_id = hex(np.random.randint(1e8))[2:]  # random uuid    

    maybe_print('agent id: ' + str(agent_id))
    maybe_print('fixed scene? ' + str(fixed_scene))

    # Print the scene we are training on. 
    if fixed_scene==1: 
        scene = sys.argv[6]
        maybe_print('Training on ' + scene)
    else: scene = 'None'

    maybe_print(scene)

    ## Make unique directory for this training run. 
    if train: 
        direc_actual = os.path.join(direc, datetime.now().strftime("%Y%m%d_%H%M%S") + '_' + str(agent_id))
        os.makedirs(direc_actual)
        maybe_print('output path: ' + direc_actual)

    tf.compat.v1.enable_v2_behavior()

    ## This line is absolutely crucial
    ## It replaces the nested_kl_divergence function defined in ppo_utils by the one we wrote in metamdpfunctions
    #ppo_utils.nested_kl_divergence = nested_kl_divergence_new
    
    ## Define cost values that will be tested. 
    cost_param_function = lambda : np.array([0.01,float(cost)])
    maybe_print('cost parameter function (main): ')
    maybe_print(cost_param_function())

    ## Define agent parameters. 
    params =    {'No': 113, 
                'Nf' : 6, 'jtrue': 1, 
                'cost_param_function' : cost_param_function, 
                'feature_space_direc': feature_space_direc, 
                'fixed_scene': fixed_scene,
                'scene': scene,
                'features' : 'vgg'}
    
    N = params['No']#*params['Nf']

    value_fc_layers = tuple(num_value_units for _ in range(num_value_layers))
    actor_fc_layers = tuple(num_actor_units for _ in range(num_actor_layers))

    # learning_rate = 0.0001
    # replay_buffer_capacity = 1000       # The amount of steps (not episodes) saved in the buffer
    # value_fc_layers = (N,N,N)           # The number of units in the intermediate (dense) layers of the value network
    # actor_fc_layers = (N,N,N)           # The number of units in the intermediate (dense) layers of the actor network
    # num_eval_episodes = 50              # The number of episode to average over when computing reward for the stochastic policy
    # num_iterations = 100000
    # collect_episodes_per_iteration = 25 # The number of episodes to collect per iteration
    # log_interval = 100                  # How often to log the loss
    # eval_interval = 100                 # How often to calculate and log returns
    # policy_checkpoint_interval = 100000  # How often to save the policy
    # num_epochs = 10                     # Number of training steps to take per batch of episodes
    # method = 'PPO'

    preprocessing_layers = {
        'F': tf.keras.models.Sequential([tf.keras.layers.Dense(N)]),
        'J': tf.keras.models.Sequential([tf.keras.layers.Dense(N)]),
        'ftarget': tf.keras.models.Sequential([tf.keras.layers.Dense(N)]),
        'object_locs': tf.keras.models.Sequential([tf.keras.layers.Dense(N)]),
        'posterior': tf.keras.models.Sequential([tf.keras.layers.Dense(N)]),
        # 'cost_params': tf.keras.models.Sequential([tf.keras.layers.Dense(N)])
    }

    preprocessing_combiner = tf.keras.layers.Concatenate(axis=-1)
    
    allowed_actions = allowed_actions
    
    train_py_env = load_environment(params,allowed_actions)
    eval_py_env = load_environment(params,allowed_actions)

    train_env = tf_py_environment.TFPyEnvironment(train_py_env)
    eval_env = tf_py_environment.TFPyEnvironment(eval_py_env)

    if method=='PPO':
        tf_agent = load_ppo_agent(train_env,actor_fc_layers,value_fc_layers,preprocessing_layers,
                                  preprocessing_combiner,learning_rate,learning_rate_decay,epochs_per_batch)
    elif method=='Reinforce':
        tf_agent = load_reinforce_agent(train_env,actor_fc_layers,preprocessing_layers,
                                  preprocessing_combiner,learning_rate,epochs_per_batch)

    ## Run training.
    return train_agent(tf_agent,train_env,eval_env,maximum_episodes,episodes_per_batch,epochs_per_batch,log_interval,eval_interval,policy_checkpoint_interval,replay_buffer_capacity,num_eval_episodes,num_eval_final,direc_actual,verbose=verbose)


def main():
    parser = ArgumentParser()
    parser.add_argument('--cost', default=0.01)
    parser.add_argument('--direc', default='out')
    parser.add_argument('--feature_space_direc', default='.')
    parser.add_argument('--agent_id', default='')
    parser.add_argument('--scene', default='')
    # parser.add_argument('--no_train', action='store_true')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    allowed_actions = ['fixate','terminate']
    
    # config = tf.ConfigProto(device_count={'CPU': 1})
    # sess = tf.Session(config=config)
    # with sess.as_default():
    train_model(
        cost = args.cost,
        direc = args.direc,
        feature_space_direc = args.feature_space_direc,
        agent_id = args.agent_id,
        fixed_scene = args.scene != '',
        scene = args.scene,
        # train = not args.no_train,
        verbose = not args.quiet,
        allowed_actions = allowed_actions
    )

if __name__ == "__main__":
    main()

    