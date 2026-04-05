"""
evaluate.py — 正式的評估與展示腳本。
"""

import os
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from rl_example.utils.config import load_config
from rl_example.envs.builder import build_eval_env

def parse_args():
    parser = argparse.ArgumentParser(description="評估/展示已訓練的模型")
    parser.add_argument("--config", type=str, default="configs/ppo_cartpole.yaml", help="對應的 YAML 設定檔")
    parser.add_argument("--render", action="store_true", help="是否渲染視窗觀看 Agent 玩遊戲")
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = load_config(args.config)
    setup_cfg = cfg["setup"]
    
    model_path = os.path.join(setup_cfg["save_dir"], setup_cfg["experiment_name"])
    env_id = setup_cfg["env_id"]

    print("=" * 60)
    print(f"📊 評估模型: {model_path}")
    print("=" * 60)

    if not os.path.exists(model_path + ".zip"):
        print(f"❌ 找不到模型檔案: {model_path}.zip")
        print("請先執行練指令： python scripts/train.py")
        return

    # 建立評估用環境
    render_mode = "human" if args.render else None
    eval_env = build_eval_env(env_id, render_mode)

    # 載入模型
    print("載入模型中...")
    model = PPO.load(model_path, env=eval_env)
    
    if args.render:
        # 如果使用者想要看畫面，我們執行自訂跑數列
        print("\n開始展示 (觀看視窗)...")
        obs, info = eval_env.reset()
        done = False
        step = 0
        total_reward = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            step += 1
            total_reward += reward
            done = terminated or truncated

        print(f"🎭 展示結束！總步數: {step}, 總獎勵: {total_reward}")

    else:
        # 如果只是想客觀評估分數
        print("\n開始進行標準統計測試 (10 個 Episodes)...")
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
        print(f"💯 評估結果: 平均獎勵 = {mean_reward:.2f} ± {std_reward:.2f}")

    eval_env.close()

if __name__ == "__main__":
    main()
