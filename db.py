"""SQLite 数据层：订单、物流、工单。

设计要点：
- 工单用 AUTOINCREMENT 主键 + ticket_id UNIQUE，数据库层面保证并发不撞号；
  旧版「时间戳 + len(tickets)%100」在并发下必然重复。
- 每次写操作独立连接 + 短事务，写完即关，避免全局连接跨线程共享。
- 订单/物流种子数据只写入一次（INSERT OR IGNORE），可重复启动。

本模块不依赖 agent.py，避免循环导入。
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path("ecom.db")

# 合成种子数据：与改造前的 ORDERS / SHIP 保持一致，保证答复口径不变。
SEED_ORDERS = {
    "1001": {"user_id": "U1001", "phone_tail": "8823", "status": "已发货", "amount": 99.0},
    "1002": {"user_id": "U1002", "phone_tail": "4410", "status": "已签收", "amount": 199.0},
    "1003": {"user_id": "U1001", "phone_tail": "8823", "status": "待发货", "amount": 59.0},
}

SEED_SHIPMENTS = {
    "1001": {"carrier": "顺丰", "no": "SF123", "status": "运输中"},
    "1002": {"carrier": "京东", "no": "JD456", "status": "已签收"},
}

_init_lock = threading.Lock()
_initialized = set()


def connect(path=None):
    """每次操作开一个短连接，check_same_thread=False 供 FastAPI 线程池使用。"""
    conn = sqlite3.connect(str(path or DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(path=None):
    """幂等建表 + 写入种子数据；同进程内对同一路径只初始化一次。"""
    target = str(path or DB_PATH)
    with _init_lock:
        if target in _initialized:
            return
        conn = connect(target)
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id   TEXT PRIMARY KEY,
                    user_id    TEXT NOT NULL,
                    phone_tail TEXT NOT NULL,
                    status     TEXT NOT NULL,
                    amount     REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shipments (
                    order_id TEXT PRIMARY KEY,
                    carrier  TEXT NOT NULL,
                    no       TEXT NOT NULL,
                    status   TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket_id  TEXT NOT NULL UNIQUE,
                    type       TEXT NOT NULL,
                    user_id    TEXT NOT NULL,
                    summary    TEXT NOT NULL,
                    reason     TEXT NOT NULL DEFAULT '',
                    status     TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)
            for oid, o in SEED_ORDERS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO orders"
                    "(order_id,user_id,phone_tail,status,amount) VALUES(?,?,?,?,?)",
                    (oid, o["user_id"], o["phone_tail"], o["status"], o["amount"]))
            for oid, s in SEED_SHIPMENTS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO shipments(order_id,carrier,no,status) VALUES(?,?,?,?)",
                    (oid, s["carrier"], s["no"], s["status"]))
            conn.commit()
            _initialized.add(target)
        finally:
            conn.close()


def get_order(order_id, path=None):
    init_db(path)
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT order_id,user_id,phone_tail,status,amount FROM orders WHERE order_id=?",
            (str(order_id),)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_shipment(order_id, path=None):
    init_db(path)
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT carrier,no,status FROM shipments WHERE order_id=?",
            (str(order_id),)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def save_ticket(kind, summary, reason="", user_id="U1001", path=None):
    """建单：事务内先取自增 seq 生成唯一 ticket_id，再插入。

    ticket_id 形如 T20261129164435-0007，seq 来自数据库，
    10 个并发请求各自拿到不同的 seq，不会撞号。
    """
    init_db(path)
    conn = connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        seq = conn.execute("SELECT COALESCE(MAX(seq),0)+1 AS n FROM tickets").fetchone()["n"]
        tid = "T" + time.strftime("%Y%m%d%H%M%S") + "-" + str(seq).zfill(4)
        created = time.strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT INTO tickets(ticket_id,type,user_id,summary,reason,status,created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (tid, kind, user_id, summary, reason, "待处理", created))
        conn.commit()
        return {"ok": True, "ticket_id": tid, "status": "待处理"}
    except sqlite3.IntegrityError:
        conn.rollback()
        raise
    finally:
        conn.close()


def load_tickets(path=None):
    init_db(path)
    conn = connect(path)
    try:
        rows = conn.execute(
            "SELECT ticket_id,type AS 'type',user_id,summary,reason,status,created_at"
            " FROM tickets ORDER BY seq").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def ticket_count(path=None):
    init_db(path)
    conn = connect(path)
    try:
        return conn.execute("SELECT COUNT(*) AS n FROM tickets").fetchone()["n"]
    finally:
        conn.close()


def import_json_tickets(json_path, db_path=None):
    """一次性迁移旧 tickets.json 到 DB，跳过已存在的 ticket_id。"""
    p = Path(json_path)
    if not p.exists():
        return 0
    records = json.loads(p.read_text(encoding="utf-8"))
    init_db(db_path)
    conn = connect(db_path)
    migrated = 0
    try:
        for r in records:
            cur = conn.execute(
                "INSERT OR IGNORE INTO tickets"
                "(ticket_id,type,user_id,summary,reason,status,created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (r.get("ticket_id", ""), r.get("type", "咨询"), r.get("user_id", "U1001"),
                 r.get("summary", ""), r.get("reason", ""), r.get("status", "待处理"),
                 r.get("created_at", "")))
            migrated += cur.rowcount
        conn.commit()
        return migrated
    finally:
        conn.close()
