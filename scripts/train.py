"""
train.py — 正式的訓練入口腳本。

這支腳本位於 scripts 資料夾，它負責組裝我們所有的商業邏輯 (設定檔、環境、SB3)。
從這裡開始執行實驗。
"""

import os
import argparse
from stable_baselines3 import PPO

# 引入我們自己封裝的核心模組
from rl_example.utils.config import load_config
from rl_example.envs.builder import build_vectorized_env

def parse_args():
    parser = argparse.ArgumentParser(description="訓練 SB3 PPO 模型")
    parser.add_argument("--config", type=str, default="configs/ppo_cartpole.yaml", help="YAML 設定檔路徑")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. 載入設定檔
    cfg = load_config(args.config)
    setup_cfg = cfg["setup"]
    ppo_cfg = cfg["ppo"]
    
    print("=" * 60)
    print(f"🚀 開始訓練: {setup_cfg['experiment_name']}")
    print(f"📄 使用設定檔: {args.config}")
    print("=" * 60)

    # 確保輸出目錄存在
    os.makedirs(setup_cfg["save_dir"], exist_ok=True)
    os.makedirs(setup_cfg["log_dir"], exist_ok=True)

    # 2. 建立訓練環境
    env = build_vectorized_env(
        env_id=setup_cfg["env_id"],
        n_envs=setup_cfg["n_envs"],
        seed=setup_cfg["seed"]
    )

    # 3. 初始化 SB3 PPO 模型
    print("\n初始化模型參數:")
    for k, v in ppo_cfg.items():
        print(f"  - {k}: {v}")

    model = PPO(
        env=env,
        tensorboard_log=setup_cfg["log_dir"],
        verbose=1,
        **ppo_cfg  # 直接把 yaml 裡面的 PPO 超參數解包傳入
    )

    # 4. 開始訓練
    print(f"\n開始訓練 (總步數: {cfg['training']['total_timesteps']})....")
    model.learn(
        total_timesteps=cfg["training"]["total_timesteps"],
        tb_log_name=setup_cfg["experiment_name"]
    )

    # 5. 儲存模型
    save_path = os.path.join(setup_cfg["save_dir"], setup_cfg["experiment_name"])
    model.save(save_path)
    print(f"\n✅ 訓練完成！模型已儲存至 '{save_path}.zip'")
    
    env.close()

if __name__ == "__main__":
    main()
