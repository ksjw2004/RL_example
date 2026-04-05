"""
config.py — YAML 設定檔載入工具。

業界標準：永遠不要把超參數硬編碼 (Hardcode) 在程式裡。
使用 YAML 管理可以讓你輕鬆執行多種實驗。
"""

import yaml
from pathlib import Path
from typing import Any, Dict

def load_config(config_path: str) -> Dict[str, Any]:
    """載入 YAML 設定檔。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到設定檔: {config_path}")
        
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    return config
