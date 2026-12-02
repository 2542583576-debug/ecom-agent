"""结构化可观测日志（JSONL 追加写 + SQLite 审计镜像）。

设计边界：
- 只记录工程事件（节点耗时 / 一轮汇总），不记录问题原文、模型答复或凭证字段。
- 写入失败一律静默降级，绝不影响 Agent 主流程。
- 路径可通过 set_log_path() / set_db_path() 注入，便于自检隔离与多实例部署。
- JSONL 是主日志；agent_run_events 是工程审计镜像。
"""
import config
import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
LOG_PATH = Path(os.environ.get("OBS_LOG", DATA_DIR / "obs.jsonl"))
DB_PATH = Path(os.environ.get("OBS_DB", DATA_DIR / "ecom.db"))
_lock = threading.Lock()


SENSITIVE_KEYS = {
    "phone_tail", "user_id", "verify_token", "token", "code",
    "api_key", "authorization", "password", "secret",
}
MASK = "****"


def set_log_path(path):
    """切换日志路径，返回旧路径（自检用）。"""
    global LOG_PATH
    old = LOG_PATH
    LOG_PATH = Path(path)
    return old


def set_db_path(path):
    """切换审计库路径，返回旧路径（自检用）。"""
    global DB_PATH
    old = DB_PATH
    DB_PATH = Path(path)
    return old


def _now_iso():

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def redact(value):
    """递归脱敏：敏感键的值一律替换为 ****，其余结构保留。"""
    if isinstance(value, dict):
        return {
            k: (MASK if k.lower() in SENSITIVE_KEYS else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def _persist(record):
    """把已脱敏事件镜像到 SQLite；任何失败都静默吞掉。"""
    try:
        import db as store
        return store.save_run_event(record, path=DB_PATH)
    except Exception:
        return False


def emit(event):
    """追加一条 JSON 行，并同步到审计表；失败时不影响主流程。"""
    record = redact(event)
    record.setdefault("ts", _now_iso())

    written = False
    try:
        path = LOG_PATH
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        written = True
    except Exception:
        pass

    _persist(record)
    return written



def read_events(path=None):
    """读取日志行；文件不存在或损坏时跳过，不抛异常。"""
    target = Path(path) if path is not None else LOG_PATH
    if not target.exists():
        return []
    out = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def percentile(values, p):
    """最近秩百分位（nearest-rank）。p 取 0~1；空列表返回 0.0。"""
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    if not 0 < p <= 1:
        raise ValueError("p 必须在 (0, 1] 区间")
    idx = max(0, math.ceil(p * len(data)) - 1)
    return round(data[idx], 3)


def summarize(events, node=None):
    """按节点聚合耗时：count / p50 / p95 / min / max（单位 ms）。"""
    rows = [e for e in events if e.get("event") == "node"]
    if node is not None:
        rows = [e for e in rows if e.get("node") == node]
    values = [float(e.get("duration_ms") or 0) for e in rows]
    return {
        "count": len(values),
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "min_ms": round(min(values), 3) if values else 0.0,
        "max_ms": round(max(values), 3) if values else 0.0,
    }


def summarize_by_node(events):
    """按节点名分组聚合，键为节点名。"""
    names = sorted({e.get("node") for e in events
                    if e.get("event") == "node" and e.get("node")})
    return {name: summarize(events, name) for name in names}
