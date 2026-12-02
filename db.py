"""SQLite 数据层：订单、物流、工单。

设计要点：
- 工单用 AUTOINCREMENT 主键 + ticket_id UNIQUE，数据库层面保证并发不撞号；
  旧版「时间戳 + len(tickets)%100」在并发下必然重复。
- 每次写操作独立连接 + 短事务，写完即关，避免全局连接跨线程共享。
- 订单/物流种子数据只写入一次（INSERT OR IGNORE），可重复启动。

本模块不依赖 agent.py，避免循环导入。
"""
import config
import hashlib
import hmac
import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
DB_PATH = Path(os.environ.get("DB_PATH", DATA_DIR / "ecom.db"))
HMAC_SECRET = os.environ.get("PHONE_TAIL_HMAC_SECRET", "dev-only-change-me")


def now_local():
    """统一写入本地时间字符串，避免 SQLite datetime('now') 的 UTC 与 Python 本地时间混用。"""
    return time.strftime("%Y-%m-%d %H:%M:%S")

# SLA 示例策略，可按业务调整；格式异常时返回 None，不阻断建单。
SLA_HOURS = {"普通": 24, "紧急": 4}


def compute_due_at(created_at, priority):
    try:
        dt = datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
        return (dt + timedelta(hours=SLA_HOURS.get(priority, 24))).strftime(
            "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def phone_tail_hash(order_id, phone_tail):
    msg = f"{order_id}:{phone_tail}".encode("utf-8")
    return hmac.new(HMAC_SECRET.encode("utf-8"), msg, hashlib.sha256).hexdigest()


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


def _apply_sql(conn, sql):
    """在事务内逐条执行 SQL，避免 executescript 隐式提交打断原子性。"""
    for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
        conn.execute(stmt)


MIGRATIONS = [
    (1, """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            phone_tail_hash TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            phone_tail TEXT NOT NULL,
            status TEXT NOT NULL,
            amount REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS shipments (
            order_id TEXT PRIMARY KEY,
            carrier TEXT NOT NULL,
            no TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tickets (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT NOT NULL UNIQUE,
            type TEXT NOT NULL,
            user_id TEXT NOT NULL,
            summary TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT OR IGNORE INTO users(user_id,phone_tail_hash)
            VALUES('U1001',''),('U1002','');
        INSERT OR IGNORE INTO orders(order_id,user_id,phone_tail,status,amount)
            VALUES('1001','U1001','8823','已发货',99.0),
                  ('1002','U1002','4410','已签收',199.0),
                  ('1003','U1001','8823','待发货',59.0);
        INSERT OR IGNORE INTO shipments(order_id,carrier,no,status)
            VALUES('1001','顺丰','SF123','运输中'),
                  ('1002','京东','JD456','已签收');
    """),
    (2, """
        CREATE TABLE orders_new (
            order_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES users(user_id),
            phone_tail TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('待发货','已发货','已签收')),
            amount REAL NOT NULL CHECK(amount >= 0),
            created_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
        );
        INSERT INTO orders_new(order_id,user_id,phone_tail,status,amount)
            SELECT order_id,user_id,phone_tail,status,amount FROM orders;
        DROP TABLE orders;
        ALTER TABLE orders_new RENAME TO orders;

        CREATE TABLE shipments_new (
            order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
            carrier TEXT NOT NULL,
            no TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('待发货','运输中','派送中','已签收'))
        );
        INSERT INTO shipments_new(order_id,carrier,no,status)
            SELECT order_id,carrier,no,status FROM shipments;
        DROP TABLE shipments;
        ALTER TABLE shipments_new RENAME TO shipments;

        CREATE TABLE tickets_new (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT NOT NULL UNIQUE,
            type TEXT NOT NULL,
            user_id TEXT NOT NULL REFERENCES users(user_id),
            summary TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL CHECK(status IN ('待处理','处理中','已关闭')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
            dedupe_key TEXT
        );
        INSERT INTO tickets_new(seq,ticket_id,type,user_id,summary,reason,status,created_at)
            SELECT seq,ticket_id,type,user_id,summary,reason,status,created_at FROM tickets;
        DROP TABLE tickets;
        ALTER TABLE tickets_new RENAME TO tickets;
        CREATE UNIQUE INDEX IF NOT EXISTS idx_tickets_dedupe
            ON tickets(dedupe_key) WHERE dedupe_key IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_orders_user_status ON orders(user_id,status);
        CREATE INDEX IF NOT EXISTS idx_tickets_status_created ON tickets(status,created_at);
        CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id);
    """),
    (3, """
        CREATE TABLE IF NOT EXISTS agent_run_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            session_id  TEXT,
            event       TEXT NOT NULL,
            node        TEXT NOT NULL,
            tool_name   TEXT,
            ok          INTEGER,
            duration_ms REAL,
            detail      TEXT,
            created_at  TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_agent_run_events_run
            ON agent_run_events(run_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_agent_run_events_node
            ON agent_run_events(node, created_at);
    """),
    (4, """
        ALTER TABLE tickets ADD COLUMN assignee TEXT;
        ALTER TABLE tickets ADD COLUMN priority TEXT NOT NULL DEFAULT '普通';
        ALTER TABLE tickets ADD COLUMN closed_at TEXT;
        CREATE INDEX IF NOT EXISTS idx_tickets_priority_status
            ON tickets(priority, status);
    """),
    (5, """
        ALTER TABLE orders ADD COLUMN phone_tail_hash TEXT;
    """),
    (6, """
        UPDATE orders SET phone_tail = '';
    """),
    (7, """
        UPDATE tickets
           SET updated_at = created_at
         WHERE updated_at < created_at;
    """),
    (8, """
        CREATE TABLE IF NOT EXISTS ticket_events (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id    TEXT NOT NULL,
            event        TEXT NOT NULL,
            from_status  TEXT,
            to_status    TEXT,
            actor        TEXT,
            note         TEXT,
            detail       TEXT,
            created_at   TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_ticket_events_ticket
            ON ticket_events(ticket_id, id);
    """),
    (9, """
        ALTER TABLE tickets ADD COLUMN version INTEGER NOT NULL DEFAULT 1;
    """),
    (10, """
        ALTER TABLE tickets ADD COLUMN first_response_at TEXT;
        ALTER TABLE tickets ADD COLUMN due_at TEXT;
        UPDATE tickets SET due_at = datetime(created_at, '+24 hours')
         WHERE priority='普通' AND due_at IS NULL;
        UPDATE tickets SET due_at = datetime(created_at, '+4 hours')
         WHERE priority='紧急' AND due_at IS NULL;
    """),
]




def connect(path=None):
    """每次操作开一个短连接，check_same_thread=False 供 FastAPI 线程池使用。"""
    conn = sqlite3.connect(str(path or DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn



def init_db(path=None):
    """按版本执行迁移；同进程内对同一路径只初始化一次。"""
    target = str(path or DB_PATH)
    with _init_lock:
        if target in _initialized:
            return
        conn = connect(target)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations"
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            current = conn.execute(
                "SELECT COALESCE(MAX(version),0) AS v FROM schema_migrations"
            ).fetchone()["v"]

            for version, sql in MIGRATIONS:
                if version <= current:
                    continue
                _apply_sql(conn, sql)
                if version == 5:
                    # 必须在迁移 6 清空明文之前回填
                    for row in conn.execute(
                            "SELECT order_id, phone_tail FROM orders").fetchall():
                        conn.execute(
                            "UPDATE orders SET phone_tail_hash=? WHERE order_id=?",
                            (phone_tail_hash(row["order_id"], row["phone_tail"]),
                             row["order_id"]))
                conn.execute(
                    "INSERT INTO schema_migrations(version,applied_at) VALUES(?,?)",
                    (version, time.strftime("%Y-%m-%d %H:%M:%S")))

            conn.commit()
            _initialized.add(target)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()



def get_order(order_id, path=None):
    init_db(path)
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT order_id,user_id,status,amount FROM orders WHERE order_id=?",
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


def get_order_detail(order_id, phone_tail, path=None):
    """一次连接、一条 LEFT JOIN 返回买家可见的订单+物流字段。

    身份不符返回 None，调用方统一转成 AUTH_DENY_MSG；
    结果不含 user_id / phone_tail，避免凭证沿工具链扩散。
    """
    init_db(path)
    oid = str(order_id or "").strip()
    tail = str(phone_tail or "").strip()
    if not re.fullmatch(r"\d{4}", tail):
        return None
    tail_hash = phone_tail_hash(oid, tail)

    conn = connect(path)
    try:
        row = conn.execute("""
            SELECT o.order_id,
                   o.status  AS order_status,
                   o.amount,
                   s.carrier,
                   s.no      AS tracking_no,
                   s.status  AS shipment_status
            FROM orders o
            LEFT JOIN shipments s ON s.order_id = o.order_id
            WHERE o.order_id = ? AND o.phone_tail_hash = ?
        """, (oid, tail_hash)).fetchone()

        if row is None:
            return None
        return {
            "ok": True,
            "order_id": row["order_id"],
            "status": row["order_status"],
            "amount": row["amount"],
            "carrier": row["carrier"],
            "no": row["tracking_no"],
            "shipment_status": row["shipment_status"],
        }
    finally:
        conn.close()

def verify_phone_tail(order_id, phone_tail, path=None):
    """只比 HMAC，不读取或返回明文尾号。"""
    init_db(path)
    oid = str(order_id or "").strip()
    tail = str(phone_tail or "").strip()
    if not re.fullmatch(r"\d{4}", tail):
        return False
    conn = connect(path)
    try:
        row = conn.execute(
            "SELECT 1 FROM orders WHERE order_id=? AND phone_tail_hash=?",
            (oid, phone_tail_hash(oid, tail))).fetchone()
        return row is not None
    finally:
        conn.close()


def save_run_event(event, path=None):
    """把一条已脱敏观测事件落入审计表；失败由调用方静默降级。"""
    init_db(path)
    conn = connect(path)
    try:
        ok = event.get("ok")
        ok_val = None if ok is None else (1 if bool(ok) else 0)
        dur = event.get("duration_ms")
        dur_val = float(dur) if isinstance(dur, (int, float)) else None

        event_name = str(event.get("event") or "unknown")
        node = str(event.get("node") or event_name or "unknown")
        tool_name = event.get("name") or event.get("tool") or event.get("tool_name")

        detail = None
        if event_name == "run":
            keys = ("node_count", "tool_count", "answer_len")
        else:
            keys = ("error", "paused", "reason", "detail")
        payload = {k: event[k] for k in keys if k in event}
        if payload:
            detail = json.dumps(payload, ensure_ascii=False)

        conn.execute(
            "INSERT INTO agent_run_events"
            "(run_id,session_id,event,node,tool_name,ok,duration_ms,detail,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (str(event.get("run_id") or ""),
             event.get("session_id"),
             event_name,
             node,
             tool_name,
             ok_val,
             dur_val,
             detail,
             str(event.get("ts") or now_local())))
        conn.commit()
        return True
    finally:
        conn.close()


def load_run_events(run_id, path=None):
    """按写入顺序还原一条 run 的完整时间线。

    排序用自增 id 而不是 created_at：观测事件带时区、工单事件是本地朴素时间，
    混排时字符串排序不可靠；id 才是真实写入顺序。
    """
    init_db(path)
    conn = connect(path)
    try:
        rows = conn.execute("""
            SELECT id, run_id, session_id, event, node, tool_name,
                   ok, duration_ms, detail, created_at
              FROM agent_run_events
             WHERE run_id=?
             ORDER BY id
        """, (str(run_id),)).fetchall()
    finally:
        conn.close()

    out = []
    for row in rows:
        item = dict(row)
        item["seq"] = item.pop("id")
        raw = item.get("detail")
        if raw:
            try:
                item["detail"] = json.loads(raw)
            except Exception:
                item["detail"] = {"raw": raw}
        else:
            item["detail"] = None
        item["ok"] = None if item["ok"] is None else bool(item["ok"])
        out.append(item)
    return out


def append_ticket_event(ticket_id, event, from_status=None, to_status=None,
                        actor=None, note=None, detail=None, path=None):
    """向工单事件流追加一条不可变事件；失败静默降级，不影响工单主流程。"""
    conn = None
    try:
        init_db(path)
        conn = connect(path)
        conn.execute(
            "INSERT INTO ticket_events"
            "(ticket_id,event,from_status,to_status,actor,note,detail,created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (str(ticket_id), event, from_status, to_status, actor, note,
             json.dumps(detail, ensure_ascii=False) if detail else None,
             now_local()))
        conn.commit()
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


def load_ticket_events(ticket_id, path=None):
    """按写入顺序还原一张工单的完整生命周期。"""
    init_db(path)
    conn = connect(path)
    try:
        rows = conn.execute(
            "SELECT id,event,from_status,to_status,actor,note,detail,created_at"
            " FROM ticket_events WHERE ticket_id=? ORDER BY id",
            (str(ticket_id),)).fetchall()
    finally:
        conn.close()

    out = []
    for row in rows:
        item = dict(row)
        item["seq"] = item.pop("id")
        raw = item.get("detail")
        if raw:
            try:
                item["detail"] = json.loads(raw)
            except Exception:
                item["detail"] = {"raw": raw}
        else:
            item["detail"] = None
        out.append(item)
    return out


def save_ticket(kind, summary, reason="", user_id="U1001", path=None,
                dedupe_key=None, priority="普通"):
    """建单：同一 dedupe_key 只落一张单；并发下 ticket_id 仍唯一。"""
    if priority not in ("普通", "紧急"):
        return {"ok": False, "msg": "非法优先级"}
    init_db(path)
    conn = connect(path)

    try:
        conn.execute("BEGIN IMMEDIATE")
        if dedupe_key:
            row = conn.execute(
                "SELECT ticket_id,status FROM tickets WHERE dedupe_key=?",
                (dedupe_key,)).fetchone()
            if row:
                conn.commit()
                return {"ok": True, "ticket_id": row["ticket_id"],
                        "status": row["status"], "deduped": True}

        seq = conn.execute("SELECT COALESCE(MAX(seq),0)+1 AS n FROM tickets").fetchone()["n"]
        tid = "T" + time.strftime("%Y%m%d%H%M%S") + "-" + str(seq).zfill(4)
        created = now_local()
        due_at = compute_due_at(created, priority)
        conn.execute(
            "INSERT INTO tickets"
            "(ticket_id,type,user_id,summary,reason,status,created_at,updated_at,"
            "dedupe_key,priority,version,due_at)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,1,?)",
            (tid, kind, user_id, summary, reason, "待处理", created, created,
             dedupe_key, priority, due_at))
        conn.commit()
        try:
            save_run_event({
                "run_id": f"ticket:{tid}",
                "node": "save_ticket",
                "event": "ticket_created",
                "ok": True,
                "detail": {"type": kind, "priority": priority, "reason": reason},
            }, path=path)
            append_ticket_event(
                tid, "created", to_status="待处理", actor=user_id,
                detail={"type": kind, "priority": priority, "reason": reason},
                path=path)
        except Exception:
            pass  # 审计写入失败不影响建单主流程
        return {"ok": True, "ticket_id": tid, "status": "待处理", "deduped": False}
    except sqlite3.IntegrityError:
        conn.rollback()
        raise
    finally:
        conn.close()


ALLOWED_TRANSITIONS = {
    "待处理": "处理中",
    "处理中": "已关闭",
}


def transition_ticket(ticket_id, next_status=None, assignee=None, note=None,
                      priority=None, path=None, target=None, expected_version=None,
                      require_note=False):
    """按状态机推进工单；非法跃迁返回 ok=False，不抛异常。

    next_status 是 HTTP 层字段名；target 保留为旧调用方的兼容别名。
    note 不进工单主表，写入审计表 agent_run_events，保持主表字段稳定。
    require_note=True 时，关闭必须带非空 note（API 层启用，内部调用默认关闭）。
    """
    desired = next_status if next_status is not None else target
    if desired not in ALLOWED_TRANSITIONS.values():
        return {"ok": False, "msg": "非法目标状态"}
    if priority is not None and priority not in ("普通", "紧急"):
        return {"ok": False, "msg": "非法优先级"}
    if require_note and desired == "已关闭" and not (note or "").strip():
        return {"ok": False, "code": "note_required",
                "msg": "关闭工单必须填写解决说明"}

    init_db(path)
    conn = connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT status,version,first_response_at FROM tickets WHERE ticket_id=?",
            (str(ticket_id),)).fetchone()
        if row is None:
            conn.rollback()
            return {"ok": False, "msg": "工单不存在"}

        current = row["status"]
        version = row["version"]
        if ALLOWED_TRANSITIONS.get(current) != desired:
            conn.rollback()
            return {"ok": False, "msg": f"非法跃迁: {current} -> {desired}"}

        if expected_version is not None and int(expected_version) != version:
            conn.rollback()
            return {"ok": False, "code": "version_conflict",
                    "msg": f"版本冲突: 期望 {expected_version}, 实际 {version}",
                    "current_version": version}

        now = now_local()
        closed_at = now if desired == "已关闭" else None
        first_response = (
            now if desired == "处理中" and not row["first_response_at"] else None)
        cur = conn.execute(
            "UPDATE tickets"
            " SET status=?, updated_at=?, assignee=COALESCE(?,assignee),"
            "     priority=COALESCE(?,priority), closed_at=?, version=version+1,"
            "     first_response_at=COALESCE(first_response_at,?)"
            " WHERE ticket_id=? AND version=?",
            (desired, now, assignee, priority, closed_at, first_response,
             str(ticket_id), version))
        if cur.rowcount != 1:
            conn.rollback()
            return {"ok": False, "code": "version_conflict",
                    "msg": "版本冲突: 工单已被其他操作更新",
                    "current_version": version}
        conn.commit()

        detail = {"from": current, "to": desired}
        if note:
            detail["note"] = note
        if assignee:
            detail["assignee"] = assignee
        save_run_event({
            "run_id": f"ticket:{ticket_id}",
            "session_id": None,
            "event": "ticket_transition",
            "node": "transition_ticket",
            "ok": True,
            "detail": detail,
        }, path=path)
        append_ticket_event(
            ticket_id, "status_changed", from_status=current, to_status=desired,
            actor=assignee, note=note, path=path)

        return {"ok": True, "ticket_id": str(ticket_id),
                "from_status": current, "to_status": desired,
                "updated_at": now, "closed_at": closed_at,
                "version": version + 1}
    finally:
        conn.close()



def load_tickets(path=None, *, status=None, priority=None, assignee=None,
                 since=None, until=None, limit=None, offset=0):
    """按条件查询工单；过滤与分页下推到 SQL，返回顺序仍按 seq。

    limit=None 且 offset=0 时不分页，保持旧的「返回全量 list」行为。
    since/until 针对 created_at（本地时间字符串，字典序即时间序）。
    """
    init_db(path)
    where = []
    args = []
    if status:
        where.append("status = ?")
        args.append(status)
    if priority:
        where.append("priority = ?")
        args.append(priority)
    if assignee:
        where.append("assignee = ?")
        args.append(assignee)
    if since:
        where.append("created_at >= ?")
        args.append(since)
    if until:
        where.append("created_at <= ?")
        args.append(until)

    sql = (
        "SELECT ticket_id,type AS 'type',user_id,summary,reason,status,created_at,"
        "       updated_at,assignee,priority,closed_at,version,"
        "       first_response_at,due_at"
        " FROM tickets"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY seq"
    if limit is not None or offset:
        # SQLite 不支持单独 OFFSET；limit 为 None 时用 -1 表示不限条数。
        sql += " LIMIT ? OFFSET ?"
        args.extend([int(limit) if limit is not None else -1, int(offset)])

    conn = connect(path)
    try:
        rows = conn.execute(sql, args).fetchall()
    finally:
        conn.close()

    out = []
    now = now_local()
    for r in rows:
        item = dict(r)
        due = item.get("due_at")
        item["is_overdue"] = bool(
            due and item.get("status") != "已关闭" and now > due)
        out.append(item)
    return out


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
