import gym
import torch.optim as optim

import dqn_model
from double_dqn_learn import OptimizerSpec, double_dqn_learning
from utils.gym import get_env, get_wrapper_by_name
from utils.schedule import LinearSchedule
from utils.cmd_kwargs import get_cmd_kwargs

default_kwargs = {
    "batch_size": 32,
    "gamma": 0.99,
    "replay_buffer_size": 1000000,
    "learning_starts": 50000,
    "learning_freq": 4,
    "frame_history_len": 4,
    "target_update_freq": 10000,
    "save_path": None,
    "log_every_n_steps": 3000,
    "exploration_steps": 1000000,
    "exploration_min": 0.1,
    "gym_task_index": 3,
    "lr": 1e-3,
    "weight_decay": 0,
    "model": "DQN_SEPARABLE",
    "optimizer": "Adam",
}

optimizer_specs = {
    "RMSProp": OptimizerSpec(
        constructor=optim.RMSprop,
        kwargs=dict(lr=0.00025, alpha=0.95, eps=0.01),
    ),
    "Adam": OptimizerSpec(
        constructor=optim.Adam,
        kwargs={}  # TODO: Get from args
    )
}

if __name__ == '__main__':
    # Get Atari games.
    benchmark = gym.benchmark_spec('Atari40M')

    modified_kwargs = dict(default_kwargs, **get_cmd_kwargs())
    print("Starting with args:")
    print(modified_kwargs)

    # Change the index to select a different game.
    task = benchmark.tasks[modified_kwargs["gym_task_index"]]

    # Run training
    seed = 0 # Use a seed of zero (you may want to randomize the seed!)
    env = get_env(task, seed)
    print(task)
    print(task.max_timesteps)

    def stopping_criterion(env):
        # notice that here t is the number of steps of the wrapped env,
        # which is different from the number of steps in the underlying env
        return get_wrapper_by_name(env, "Monitor").get_total_steps() >= task.max_timesteps

    optimizer_spec = OptimizerSpec(
        constructor=optim.Adam,
        kwargs={k: modified_kwargs[k] for k in ['lr', 'weight_decay']}
    )

    exploration_schedule = LinearSchedule(modified_kwargs["exploration_steps"], modified_kwargs["exploration_min"])

    double_dqn_learning(
        env=env,
        q_func=getattr(dqn_model, modified_kwargs['model']),
        optimizer_spec=modified_kwargs['optimizer'],
        exploration=exploration_schedule,
        stopping_criterion=stopping_criterion,
        **modified_kwargs
    )
