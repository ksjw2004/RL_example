"""
builder.py — 封裝 SB3 的環境建立邏輯。

雖然 SB3 提供了 make_vec_env，但我們通常會需要：
1. 統一的種子 (Seed) 設定
2. 加入特定的 Wrapper (例如: 影像縮放、Reward 調整)
"""

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv
import gymnasium as gym

# 如果你有自己寫的 Wrapper，就會在這裡 import
# from rl_example.envs.wrappers import NormalizeObservationWrapper

def build_vectorized_env(env_id: str, n_envs: int, seed: int = 42) -> VecEnv:
    """
    建立並行向量化環境，用於訓練。
    可以在這裡統一加入 Wrapper。
    """
    env = make_vec_env(
        env_id, 
        n_envs=n_envs, 
        seed=seed,
        # wrapper_class=NormalizeObservationWrapper  <-- 在這邊插入你寫好的特徵加工管線
    )
    return env

def build_eval_env(env_id: str, render_mode: str | None = None) -> gym.Env:
    """
    建立單一環境，用於評估或展示 (推論)。
    """
    env = gym.make(env_id, render_mode=render_mode)
    
    # 手動套用 Wrapper
    # env = NormalizeObservationWrapper(env) 
    
    return env
