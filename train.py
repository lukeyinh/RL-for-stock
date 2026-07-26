# Test-Run-2
from pathlib import Path
import time
from datetime import datetime

import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
gpu_id = 0 # Change to your desired GPU index (e.g., 0, 1, 2)  # Test-run-2
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

from gymnasium import wrappers
from ignite.engine import Engine, Events # pip install pytorch-ignite
from ignite.contrib.handlers import tensorboard_logger as tb_logger

#%%

from lib.experience import ExperienceReplayBuffer, ExperienceSourceFirstLast
from lib.agent import TargetNet, DQNAgent
from lib.action_selectors import EpsilonGreedyActionSelector, EpsilonTracker
from lib.ignite import PeriodEvents

#%%

from environ import StocksEnv
import models
from actions import Actions
from utils import load_normalized, setup_ignite

METRICS = ( 'episode_reward', 'episode_steps', 'order_profits', 'order_steps' )

#%%

@torch.no_grad()
def calc_values_of_states(states, net, device="cpu"):
    mean_vals = []
    for batch in np.array_split(states, 64):
        states_v = torch.tensor(batch).to(device)
        action_values_v = net(states_v)
        best_action_values_v = action_values_v.max(1)[0]
        mean_vals.append(best_action_values_v.mean().item())
    return np.mean(mean_vals)


def unpack_batch(batch):
    states, actions, rewards, dones, last_states = [], [], [], [], []
    for exp in batch:
        state = np.asarray(exp.state)
        states.append(state)
        actions.append(exp.action)
        rewards.append(exp.reward)
        dones.append(exp.last_state is None)
        if exp.last_state is None:
            last_states.append(state)       # the result will be masked anyway
        else:
            last_states.append(np.asarray(exp.last_state))
    return np.asarray(states), np.array(actions), np.array(rewards, dtype=np.float32), \
           np.array(dones, dtype=np.uint8), np.asarray(last_states)


def calc_loss(batch, net, tgt_net, gamma, device="cpu"):
    states, actions, rewards, dones, next_states = unpack_batch(batch)

    states_v = torch.tensor(states).to(device)
    next_states_v = torch.tensor(next_states).to(device)
    actions_v = torch.tensor(actions).to(device)
    rewards_v = torch.tensor(rewards).to(device)
    done_mask = torch.BoolTensor(dones).to(device)

    state_action_values = net(states_v).gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    next_state_actions = net(next_states_v).max(1)[1]
    next_state_values = tgt_net(next_states_v).gather(1, next_state_actions.unsqueeze(-1)).squeeze(-1)
    next_state_values[done_mask] = 0.0

    expected_state_action_values = next_state_values.detach() * gamma + rewards_v
    return nn.SmoothL1Loss()(state_action_values, expected_state_action_values) # 2026-07-20 Switch from MSE to SmoothL1 loss to handle outlier bars and noisy return targets


def batch_generator(buffer: ExperienceReplayBuffer, initial: int, batch_size: int):
    buffer.populate(initial)
    while True:
        buffer.populate(1)
        yield buffer.sample(batch_size)
        

def validation_run(env, net, episodes=100, device="cpu", epsilon=0.02, commission=0.01, metrics=('episode_reward', 'episode_steps', 'order_profits',  'order_steps')):
    stats = { metric: [] for metric in metrics }

    for episode in range(episodes):
        obs, _ = env.reset()

        total_reward = 0.0
        position = None
        position_steps = None
        episode_steps = 0

        while True:
            obs_v = torch.tensor([obs]).to(device)
            out_v = net(obs_v)

            action_idx = out_v.max(dim=1)[1].item()
            if np.random.random() < epsilon:
                action_idx = env.action_space.sample()
            action = Actions(action_idx)

            close_price = env._state._cur_close()

            if action == Actions.Buy and position is None:
                position = close_price
                position_steps = 0
            elif action == Actions.Close and position is not None:
                profit = close_price - position - (close_price + position) * commission / 100
                profit = 100.0 * profit / position
                stats['order_profits'].append(profit)
                stats['order_steps'].append(position_steps)
                position = None
                position_steps = None

            obs, reward, done, _, _ = env.step(action_idx)
            total_reward += reward
            episode_steps += 1
            if position_steps is not None:
                position_steps += 1
            if done:
                if position is not None:
                    profit = close_price - position - (close_price + position) * commission / 100
                    profit = 100.0 * profit / position
                    stats['order_profits'].append(profit)
                    stats['order_steps'].append(position_steps)
                break

        stats['episode_reward'].append(total_reward)
        stats['episode_steps'].append(episode_steps)

    return { key: np.mean(vals) for key, vals in stats.items() }

#%%
if __name__ == "__main__":
    with open("config.yaml", "r") as f:
        args = yaml.safe_load(f)      
    
    base_dir = Path( args['BASE_DIR'] )
    model_type = args['TRAIN_MODEL']
    checkpoint_path = args['CHECKPOINT_PATH']
    
    now = datetime.now().isoformat(timespec='minutes')
    run_name = f"{model_type.lower()}_{now}"
    saves_path = base_dir / checkpoint_path / run_name
    saves_path.mkdir(parents=True, exist_ok=True)

    train_path = base_dir / args['TRAIN']
    val_path = base_dir / args['VALIDATION']

    if model_type == 'FF':
        state_1d = False
    elif model_type == 'CONV1D':
        state_1d = True

    use_volumes = args.get('VOLUMES', True)

    if train_path.is_file():
        stock_data = {"NQ": load_normalized(train_path, max_gap_minutes=args['MAX_GAP_MINUTES'])}
        env = StocksEnv( stock_data, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], volumes=use_volumes )
        env_tst = StocksEnv( stock_data, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], volumes=use_volumes )
    elif train_path.is_dir():
        env = StocksEnv.from_dir(train_path, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], max_gap_minutes=args['MAX_GAP_MINUTES'], volumes=use_volumes)
        env_tst = StocksEnv.from_dir(train_path, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], max_gap_minutes=args['MAX_GAP_MINUTES'], volumes=use_volumes)
    else:
        raise RuntimeError("No data to train on")

    env = wrappers.TimeLimit(env, max_episode_steps=1000)

    if val_path.is_file():
        val_data = {"NQ": load_normalized(val_path, max_gap_minutes=args['MAX_GAP_MINUTES'])}
        env_val = StocksEnv(val_data, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], volumes=use_volumes)
    elif val_path.is_dir():
        env_val = StocksEnv.from_dir(val_path, bars_count=args['BARS_COUNT'], state_1d=state_1d, commission=args['COMMISSION_PERC'], max_gap_minutes=args['MAX_GAP_MINUTES'], volumes=use_volumes)
    else:
        raise RuntimeError("No validation data to evaluate on")

    if model_type == 'FF':
        net = models.SimpleFFDQN( env.observation_space.shape[0], env.action_space.n ).to(device)
    elif model_type == 'CONV1D':
        net = models.DQNConv1D( env.observation_space.shape, env.action_space.n ).to(device)
        
    tgt_net = TargetNet(net)

    selector = EpsilonGreedyActionSelector(args['EPS_START'])
    eps_tracker = EpsilonTracker( selector, args['EPS_START'], args['EPS_FINAL'], args['EPS_STEPS'] )
    agent = DQNAgent(net, selector, device=device)
    exp_source = ExperienceSourceFirstLast( env, agent, args['GAMMA'], steps_count=args['REWARD_STEPS'] )
    buffer = ExperienceReplayBuffer( exp_source, args['REPLAY_SIZE'] )
    optimizer = optim.Adam(net.parameters(), lr=args['LEARNING_RATE'])

    # (Learning Rate scheduler): decays LR to ~0 over the course of training instead
    # of holding it fixed at args['LEARNING_RATE'] for all MAX_STEPS.
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args['MAX_STEPS'])

    def process_batch(engine, batch):
        optimizer.zero_grad()
        loss_v = calc_loss( batch, net, tgt_net.target_model, gamma=args['GAMMA'] ** args['REWARD_STEPS'], device=device)
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0) # 2026-07-20 Clip gradients/TD errors to maintain training stability against noisy rewards
        optimizer.step()

        # LR scheduler: adjust the learning rate after every single training step.
        # To test LR alone, keep this line and comment out the Soft Target line below
        # (and also comment out `tgt_net.sync()` removal in sync_eval -- see note there).
        # scheduler.step()

        # (Soft Target updates): blend target net every iteration instead of
        # a full hard copy every 1000 steps. Comment out this line to test LR alone.
        tgt_net.alpha_sync(alpha=1 - 0.001)

        eps_tracker.frame(engine.state.iteration)
        if getattr(engine.state, "eval_states", None) is None:
            eval_states = buffer.sample(args['STATES_TO_EVALUATE'])
            eval_states = [ np.asarray(transition.state) for transition in eval_states ]
            engine.state.eval_states = np.asarray(eval_states)
            
        if engine.state.iteration >= args['MAX_STEPS']:
            engine.terminate()
        return { "loss": loss_v.item(), "epsilon": selector.epsilon }

    engine = Engine(process_batch)
    tb = setup_ignite(engine, exp_source, run_name, logdir=base_dir, extra_metrics=('values_mean',) )
    
    @engine.on(Events.STARTED)
    def training_start(engine: Engine): # Dynamic Progress, ETA & Total Execution Time Logger
        engine.state.start_time = time.time()
    
    @engine.on(Events.ITERATION_COMPLETED(every=10000))
    def log_progress(engine: Engine):
        current_iter = engine.state.iteration
        elapsed_time = time.time() - engine.state.start_time       
        # Calculate speed dynamically (iterations per second)
        speed = current_iter / elapsed_time if elapsed_time > 0 else 1.0
        remaining_iters = args['MAX_STEPS'] - current_iter
        remaining_seconds = max(0.0, remaining_iters / speed)        
        # Format remaining time to HH:MM:SS
        mins, secs = divmod(int(remaining_seconds), 60)
        hours, mins = divmod(mins, 60)
        eta_str = f"{hours:02d}:{mins:02d}:{secs:02d}"        
        percentage = (current_iter / args['MAX_STEPS']) * 100
        print(f"\n>>> Progress: {percentage:.2f}% | Iter: {current_iter}/{args['MAX_STEPS']} | ETA: {eta_str}")

    @engine.on(Events.COMPLETED)
    def training_completed(engine: Engine):
        total_seconds = time.time() - engine.state.start_time
        mins, secs = divmod(int(total_seconds), 60)
        hours, mins = divmod(mins, 60)
        print("\n==========================================")
        print("🎉 Training finished successfully!")        
        print(f"⏱️  Total Time Elapsed: {hours:02d}:{mins:02d}:{secs:02d}")
        print("==========================================\n")
    

    @engine.on(PeriodEvents.ITERS_1000_COMPLETED)
    def sync_eval(engine: Engine):
        # Soft Target: tgt_net.sync() (the old hard copy every 1000 steps) is intentionally
        # removed here -- alpha_sync in process_batch now handles target updates every
        # iteration instead. If testing LR alone (and comment out Soft Target line above),
        # uncomment the line below so the target net still gets updated somehow.
        # tgt_net.sync()
        
        mean_val = calc_values_of_states( engine.state.eval_states, net, device=device )
        engine.state.metrics["values_mean"] = mean_val
        if getattr(engine.state, "best_mean_val", None) is None:
            engine.state.best_mean_val = mean_val
        if engine.state.best_mean_val < mean_val:
            print("%d: Best mean value updated %.3f -> %.3f" % (engine.state.iteration, engine.state.best_mean_val, mean_val))
            torch.save( net.state_dict(), saves_path / ("mean_value-%.3f.pt" % mean_val) )
            engine.state.best_mean_val = mean_val

    @engine.on(PeriodEvents.ITERS_10000_COMPLETED)
    def validate(engine: Engine):
        res = validation_run(env_tst, net, device=device, episodes=300, epsilon=0.0, commission=args['COMMISSION_PERC'], metrics=METRICS)
        # 2026-07-20 Increase episodes to 300 and set epsilon to 0 to reduce variance and noise during validation
        print("%d: tst: %s" % (engine.state.iteration, res))
        for key, val in res.items():
            engine.state.metrics[key + "_tst"] = val
        res = validation_run(env_val, net, device=device, episodes=300, epsilon=0.0, commission=args['COMMISSION_PERC'], metrics=METRICS)
        # 2026-07-20 Same as above
        print("%d: val: %s" % (engine.state.iteration, res))
        for key, val in res.items():
            engine.state.metrics[key + "_val"] = val
        val_reward = res['episode_reward']
        if getattr(engine.state, "best_val_reward", None) is None:
            engine.state.best_val_reward = val_reward
        if engine.state.best_val_reward < val_reward:
            print("Best validation reward updated: %.3f -> %.3f, model saved" % ( engine.state.best_val_reward, val_reward ))
            engine.state.best_val_reward = val_reward
            torch.save( net.state_dict(), saves_path / ("val_reward-%.3f.pt" % val_reward) )

    event = PeriodEvents.ITERS_10000_COMPLETED
    tst_metrics = [m + "_tst" for m in METRICS]
    tst_handler = tb_logger.OutputHandler( tag="test", metric_names=tst_metrics )
    tb.attach(engine, log_handler=tst_handler, event_name=event)

    val_metrics = [m + "_val" for m in METRICS]
    val_handler = tb_logger.OutputHandler( tag="validation", metric_names=val_metrics)
    tb.attach(engine, log_handler=val_handler, event_name=event)

    engine.run(batch_generator(buffer, args['REPLAY_INITIAL'], args['BATCH_SIZE']))