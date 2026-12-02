"""统一配置入口：导入即把 .env 回写进程环境。

必须在 db / obs / security / api 读取 os.getenv 之前导入本模块。
"""
import os
from pathlib import Path


def load_env(path=None):
    """读 .env；文件缺失时返回空配置，保证离线演示无需配置文件即可启动。"""
    p = Path(path) if path else Path(".env")
    if not p.exists():
        return {}
    data = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip().strip('"').strip("'")
    return data


cfg = load_env()
# 进程环境变量优先，便于 CI / 容器覆盖；.env 只补缺。
for _k, _v in cfg.items():
    os.environ.setdefault(_k, _v)

# Container writable data dir
DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
DATA_DIR.mkdir(parents=True, exist_ok=True)
