#!/usr/bin/env python3

import os
os.chdir(f'{os.getenv("HOME")}/Dropbox/is/ai/trading')

from pathlib import Path
import yaml
import numpy as np
import torch

import matplotlib.pyplot as plt

from environ import StocksEnv
from actions import Actions
import models
from utils import load_normalized

EPSILON = 0.02

#%%

with open("config.yaml", "r") as f:
    args = yaml.safe_load(f)

commission = args['COMMISSION_PERC']

base_dir = Path( args['BASE_DIR'] ) 
model_path = args['INFERENCE_MODEL']   

model_type = model_path.split('/')[1] # models/CONV1D/val_reward-0.531.pt
if model_type == 'FF':
    state_1d = False
elif model_type == 'CONV1D':
    state_1d = True

prices = load_normalized( base_dir / args['VALIDATION'], max_gap_minutes=args['MAX_GAP_MINUTES'] )

env = StocksEnv({"TEST": prices}, bars_count=args['BARS_COUNT'], reset_on_close=False, commission=commission, state_1d=state_1d, random_ofs_on_reset=False, reward_on_close=False, volumes=True)
    
if model_type == 'FF':
    net = models.SimpleFFDQN(env.observation_space.shape[0], env.action_space.n)
elif model_type == 'CONV1D':
    net = models.DQNConv1D(env.observation_space.shape, env.action_space.n)

net.load_state_dict(torch.load( base_dir / model_path, map_location=lambda storage, loc: storage, weights_only=True))

#%%

obs, _ = env.reset()
start_price = env._state._cur_close()

total_reward = 0.0
step_idx = 0
rewards = []

while True:
    step_idx += 1
    obs_v = torch.tensor([obs])
    out_v = net(obs_v)
    action_idx = out_v.max(dim=1)[1].item()
    if np.random.random() < EPSILON:
        action_idx = env.action_space.sample()
    action = Actions(action_idx)

    obs, reward, done, _, _ = env.step(action_idx)
    total_reward += reward
    rewards.append(total_reward)
    if step_idx % 100 == 0:
        print("%d: reward=%.3f" % (step_idx, total_reward))
    if done:
        break

#%%

plt_name = f"{model_type.lower()}_{Path(model_path).stem}"
plt.clf()
plt.plot(rewards)
plt.title( f"Total reward: {plt_name}" )
plt.ylabel("Reward, %")
plt.savefig( base_dir / args['FIGURE_PATH'] / f"rewards-{plt_name}.png")
plt.show()