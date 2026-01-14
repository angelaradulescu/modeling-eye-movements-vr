# import tensorflow as tf
import numpy as np
from scipy.special import expit as logistic, logit

# from tf_agents.environments import utils
# from tf_agents.environments import tf_py_environment
from metamdp import *
# from metamdp_functions import *

import os
import json
import time

## Optimization hyperparams
N_SIMS = 10000
N_GRID = 100
BOUNDS = (0.5, 0.999)
LOGIT_BOUNDS = tuple(map(logit, BOUNDS))

## Agent parameters

def objective(thresh, params, N=N_SIMS, verbose=False, return_sem=False):
    """
    Simulates a number of epsiodes in the environment with the baseline policy
    """
    params = dict(params)
    cost = float(params.pop('cost'))
    params['cost_param_function'] = lambda : np.array([0.01, cost])
    py_env = load_environment(params, allowed_actions=['fixate','terminate'])
    environment = tf_py_environment.TFPyEnvironment(py_env)
    environment.reset()

    reward = 0
    num_episodes = 0
    episode_length = 0
    
    time_step = environment.current_time_step()
    returns = []
    
    while len(returns) < N:
        if np.max(time_step.observation['posterior']) < thresh:
            action = [0,0]
        else:
            action = [0,1]
        episode_length += 1
        time_step = environment.step(action)
        reward += time_step.reward
        
        if time_step.is_first():
            returns.append(reward.numpy()[0])
            reward = 0

    returns = np.array(returns)
    avg = returns.mean()
    sem = returns.std() / np.sqrt(N)
    
    if verbose:
        print(f'{thresh:.6f} -> {avg:.6f} ± {sem:.6f}')
    if return_sem:
        return avg, sem
    else:
        return avg

def do_grid_search(params):
    from joblib import Parallel, delayed

    thresholds = logistic(np.linspace(*LOGIT_BOUNDS, N_GRID))
    jobs = (delayed(objective)(thresh, params) for thresh in thresholds)
    scores = Parallel(n_jobs=10, backend='multiprocessing')(jobs)

    return {
        'thresholds': list(map(float, thresholds)),
        'scores': list(map(float, scores)),
        'best_threshold': thresholds[np.argmax(scores)]
    }

def params_to_precompute():
    cost = 0.01

    max_Nf = {
        'vgg': 10,
        'shape': 7,
        'shape_color': 7,
        'color': 10,
    }

    for feat in ['vgg', 'shape_color', 'color', 'shape']:
        for Nf in range(1, max_Nf[feat] + 1):
            if (feat == 'shape_color'): 
                Nf_actual = Nf * 2
            else: 
                Nf_actual = Nf
            yield {
                'No': 113, 
                'Nf' : Nf_actual, 
                'jtrue': 1, 
                'cost' : 0.01,
                'feature_space_direc': '.',
                'features': feat,
                'fixed_scene': 0,
                'scene': None
            }

def param_key(params):
    if 'cost_param_function' in params:
        params = dict(params)
        params['cost'] = params.pop('cost_param_function')()[1]
    keys = ('features', 'Nf', 'No', 'jtrue', 'cost')
    return '-'.join(str(params[k]) for k in keys)

def run_threshold_optimization():
    os.makedirs('threshold_optimization', exist_ok=True)
    all_params = list(params_to_precompute())
    N = len(all_params)
    for i, params in enumerate(all_params, start=1):
        start = time.time()
        fp = f'threshold_optimization/{param_key(params)}.json'
        if os.path.isfile(fp):
            print(f"⏭ ({i}/{N}) {fp} already exists, skipping")
        else:
            print(f"🥁 ({i}/{N}) Generating {fp} ...")
            result = do_grid_search(params)
            with open(fp, 'w') as f:
                json.dump(result, f)
            runtime = round(time.time() - start)
            print(f"✅ ({i}/{N}) Wrote {fp} in {runtime} seconds")

def load_threshold_optimization(params):
    fp = f'threshold_optimization/{param_key(params)}.json'
    with open(fp) as f:
        return json.load(f)

def optimal_threshold(params):
    res = load_threshold_optimization(params)
    return res['best_threshold']

if __name__ == '__main__':
    print("Running threshold optimization. Don't hold your breath.")
    run_threshold_optimization()
