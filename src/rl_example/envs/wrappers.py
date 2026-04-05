"""
wrappers.py — 封裝各種類型的環境過濾器。

Wrappers 主要用來「加工」原本的環境，例如：
- 影像正規化 (ObservationWrapper)
- 修改獎勵機制 (RewardWrapper)
- 限制步數 (ActionWrapper 等)
"""

import gymnasium as gym
import numpy as np

class NormalizeObservationWrapper(gym.ObservationWrapper):
    """
    這是一個處理 Observation 的範例 Wrapper：
    把傳進來的值縮放到 0~1 之間，對神經網路學習有極大幫助。
    """
    def __init__(self, env):
        super().__init__(env)

    def observation(self, obs):
        # [你的商業邏輯: 加工 obs]
        # 這裡單純做個示範，實際情況可能是影像除以 255.0 等
        return obs / 100.0


class CustomRewardWrapper(gym.RewardWrapper):
    """
    這是一個處理 Reward 的範例 Wrapper：
    例如原先遊戲每走一步扣 1 分，我們改成每走一步扣 0.1 分。
    """
    def __init__(self, env):
        super().__init__(env)

    def reward(self, reward):
        # [你的商業邏輯: 加工 reward]
        return reward * 0.1
