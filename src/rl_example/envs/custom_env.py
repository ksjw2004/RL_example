"""
custom_env.py — 自訂環境範例。

當你要解決真正的商業問題 (例如股票交易、無人機控制) 時，
你不會使用 Gymnasium 內建的遊戲，而是要自己寫一個環境。
"""

import gymnasium as gym
import numpy as np

class MyCustomEnv(gym.Env):
    """
    所有的自訂環境都必須繼承 gym.Env，並實作以下核心要素。
    """
    def __init__(self, config=None):
        super().__init__()
        
        # 1. 定義動作空間 (Action Space)
        # 例如: 3 個離散動作 (0: 買入, 1: 賣出, 2: 觀望)
        self.action_space = gym.spaces.Discrete(3)
        
        # 2. 定義觀測空間 (Observation Space)
        # 例如: 包含 5 個數值的連續陣列 (例如股價特徵)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        """每局開始時重置環境，回傳初始觀測。"""
        super().reset(seed=seed)
        
        # [你的商業邏輯: 產生初始狀態]
        initial_obs = np.zeros(5, dtype=np.float32)
        info = {}  # 額外資訊
        
        return initial_obs, info

    def step(self, action):
        """Agent 採取動作後，環境如何改變。"""
        
        # [你的商業邏輯: 根據 action 更新內部狀態]
        obs = np.random.rand(5).astype(np.float32)
        
        # [你的商業邏輯: 計算獎勵]
        reward = 1.0  
        
        # [你的商業邏輯: 判斷任務是否結束]
        terminated = False  # 正常結束 (例如到達終點)
        truncated = False   # 異常結束 (例如步數上限)
        info = {}
        
        return obs, reward, terminated, truncated, info

    def render(self):
        """(選用) 畫面繪製邏輯"""
        pass
