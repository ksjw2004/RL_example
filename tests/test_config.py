"""測試 YAML 讀取功能。"""

import os
from rl_example.utils.config import load_config

def test_load_config():
    # 確保設定檔存在
    config_path = "configs/ppo_cartpole.yaml"
    assert os.path.exists(config_path), "YAML 設定檔丟失！"
    
    # 測試讀取功能
    cfg = load_config(config_path)
    
    # 斷言結構正確
    assert "setup" in cfg
    assert "training" in cfg
    assert "ppo" in cfg
    
    # 斷言預設值正確
    assert cfg["setup"]["env_id"] == "CartPole-v1"
    assert cfg["ppo"]["policy"] == "MlpPolicy"
    assert type(cfg["training"]["total_timesteps"]) == int
