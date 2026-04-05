"""測試環境封裝邏輯。"""

import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv
from rl_example.envs.builder import build_vectorized_env, build_eval_env

def test_build_vectorized_env():
    """測試能否正常建立 SB3 並行環境"""
    n_envs = 2
    env = build_vectorized_env("CartPole-v1", n_envs=n_envs, seed=42)
    
    assert isinstance(env, VecEnv)
    assert env.num_envs == n_envs
    env.close()

def test_build_eval_env():
    """測試能否建立單一環境"""
    env = build_eval_env("CartPole-v1")
    
    assert isinstance(env, gym.Env)
    
    obs, info = env.reset()
    assert obs is not None
    assert isinstance(info, dict)
    
    env.close()
