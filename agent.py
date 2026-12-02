import config
import functools
import concurrent.futures
import retriever
import base64, hashlib, json, re, time, urllib.request, urllib.error, uuid
from pathlib import Path
from typing import Any, TypedDict, Literal

RouteHint = Literal["plan", "tool_exec", "result_verify", "recover", "respond", "end", "human_gate"]

import db as store
import retriever
import obs as telemetry

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
import sqlite3
import os


class RunTrace:
    """一轮执行的显式节点轨迹。

    当前节点由隐式循环回填（镜像轨迹）；接入 LangGraph 后由图的节点直接写入。
    评测脚本只依赖 nodes / events / tool_calls 三个字段，不关心写入方是谁。
    """
    NODES = ("intent_check", "plan", "tool_exec", "result_verify", "recover", "respond")

    def __init__(self, question=""):
        self.question = question
        self.nodes = []
        self.events = []
        self.tool_calls = []
        self.run_id = None      # 观测用，与 obs.jsonl 的 run 事件关联
        self.timings = []       # 节点耗时，随 state 进 checkpoint

    def emit(self, node, **detail):
        if node not in self.NODES:
            raise ValueError("未知节点: " + node)
        self.nodes.append(node)
        self.events.append({"node": node, **detail})

    def as_dict(self):
        return {
            "question": self.question,
            "nodes": list(self.nodes),
            "events": list(self.events),
            "tool_calls": list(self.tool_calls),
            "run_id": self.run_id,
            "timings": list(self.timings),
        }


def load_env():
    """兼容旧调用：配置已由 config 模块在导入阶段加载。"""
    return dict(config.cfg)

def load_policies(path=None):
    """从外部 JSONL 加载政策知识，改政策不需改代码。"""
    p = Path(path) if path else Path(__file__).parent / "policies.jsonl"
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


cfg = load_env()
# 让 .env 成为统一配置入口：把 .env 中的值回写进程环境，
# 供 api.py / obs.py / db.py / security.py 的 os.getenv 读取。
# 已存在的进程环境变量优先，便于 CI/容器覆盖。
for _k, _v in cfg.items():
    os.environ.setdefault(_k, _v)
# 离线演示不调用 API；真实模式缺少配置时会在请求阶段得到明确错误，不在 import 阶段崩溃。
KEY = os.environ.get("BAILIAN_API_KEY", "")
EMBED_MODEL = os.environ.get("BAILIAN_EMBED_MODEL", "text-embedding-v3")
EMBED_DIM = 1024   # text-embedding-v3 默认维度；换模型须同步改这里


def _embed_fingerprint():
    """缓存有效性指纹：模型 + 维度 + 政策文本集合；任一变化整包重算。"""
    import hashlib as _h
    texts = [p["title"] + p["text"] + " " + " ".join(p["kw"]) for p in POLICIES]
    raw = json.dumps({"model": EMBED_MODEL, "dim": EMBED_DIM, "texts": texts},
                     ensure_ascii=False, sort_keys=True)
    return _h.sha256(raw.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=256)
def _text_embedding(text):
    """百炼 embedding；失败则永久降级回 bigram，避免拖垮对话。"""
    payload = {"model": EMBED_MODEL, "input": text}
    req = urllib.request.Request(
        BASE + "/embeddings",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["data"][0]["embedding"]
    except Exception as error:
        # 永久降级：一旦失败后续都走 bigram，不每轮重试拖慢响应
        retriever.set_embedder(None)
        telemetry.emit({"event": "embedding_fallback", "reason": type(error).__name__})
        return retriever._local_vec(text)

if KEY:
    retriever.set_embedder(_text_embedding)   # 无 KEY 时自动降级回 bigram，离线演示不坏
BASE = os.environ.get("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
MODEL = os.environ.get("BAILIAN_MODEL", "qwen-plus")
ME = "U1001"

# 生产默认走 SQLite（并发安全）；eval.py / ui_test.py 把 TICKETS_FILE 重定向到
# 临时 .json 做测试隔离时，仍走旧 JSON 后端——测试契约不变。
DATA_DIR = Path(os.environ.get("DATA_DIR", "."))
TICKETS_FILE = Path(os.environ.get("DB_PATH", DATA_DIR / "ecom.db"))
POLICY_VECS_FILE = Path(
    os.environ.get("POLICY_VECS_FILE", DATA_DIR / "policy_vectors.json"))


def _init_policy_vectors():
    """政策向量预计算存盘；跨进程复用。

    缓存带 meta.fingerprint（模型+维度+政策文本集合）。任一变化整包重算，
    避免换模型/改政策后旧向量仍被误用。失败返回空走 bigram。
    """
    if not KEY:
        return {}
    texts = [p["title"] + p["text"] + " " + " ".join(p["kw"]) for p in POLICIES]
    fingerprint = _embed_fingerprint()
    try:
        blob = json.loads(POLICY_VECS_FILE.read_text(encoding="utf-8")) \
            if POLICY_VECS_FILE.exists() else None
    except Exception:
        blob = None
    # 新格式含 _meta.fingerprint；旧格式（纯 text->vec）无指纹，视为失效重算。
    if (isinstance(blob, dict) and blob.get("_meta", {}).get("fingerprint") == fingerprint
            and set(blob.get("vectors", {})) == set(texts)):
        return {t: blob["vectors"][t] for t in texts}
    vectors = {}
    for t in texts:
        v = _text_embedding(t)
        if not isinstance(v, list) or len(v) != EMBED_DIM:   # 降级或维度不符，放弃存盘
            retriever.set_embedder(None)
            telemetry.emit({"event": "embedding_dim_mismatch", "dim": len(v) if isinstance(v, list) else -1})
            return {}
        vectors[t] = v
    POLICY_VECS_FILE.write_text(
        json.dumps({"_meta": {"fingerprint": fingerprint, "model": EMBED_MODEL,
                              "dim": EMBED_DIM, "count": len(texts)},
                    "vectors": vectors}, ensure_ascii=False), encoding="utf-8")
    return vectors




def _json_ticket_mode():
    return TICKETS_FILE.suffix.lower() == ".json"


def load_tickets():
    if _json_ticket_mode():
        if not TICKETS_FILE.exists():
            return []
        try:
            return json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return store.load_tickets(TICKETS_FILE)


def save_ticket(kind, summary, reason="", dedupe_key=None):
    if _json_ticket_mode():
        tickets = load_tickets()
        if dedupe_key:
            for old in tickets:
                if old.get("dedupe_key") == dedupe_key:
                    return {"ok": True, "ticket_id": old["ticket_id"],
                            "status": old.get("status", "待处理"), "deduped": True}
        tid = "T" + time.strftime("%Y%m%d%H%M%S") + str(len(tickets) % 100).zfill(2)
        ticket = {
            "ticket_id": tid, "type": kind, "user_id": ME,
            "summary": summary, "reason": reason,
            "status": "待处理", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dedupe_key": dedupe_key,
        }
        tickets.append(ticket)
        TICKETS_FILE.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "ticket_id": tid, "status": "待处理", "deduped": False}
    return store.save_ticket(kind, summary, reason, user_id=ME,
                             path=TICKETS_FILE, dedupe_key=dedupe_key)


# C 端身份绑定：合成数据，phone_tail 为下单预留手机号后四位（演示用，非真实数据）。
# 运行时订单从 SQLite 读，此处保留种子定义供评测与文档引用。
ORDERS = store.SEED_ORDERS

# 统一拒绝消息：不区分订单不存在 / 尾号错 / 非本人，防止枚举订单是否存在
AUTH_DENY_MSG = "订单号或手机号后四位不正确，无法查询"


def shipping_info(amount):
    fee = 0 if amount >= 99 else 8
    return {"free_shipping": fee == 0, "shipping_fee": fee}


SHIP = store.SEED_SHIPMENTS

POLICIES = load_policies()
retriever.set_policy_vectors(_init_policy_vectors())   # 加在这里

# 命中这些词的问题属于政策类，必须由程序保证查过知识库，不能让模型自由发挥
POLICY_HINTS = ["发票", "开票", "包邮", "运费险", "退货", "七天", "无理由", "优惠券"]

# 用户带情绪的词，仅作语气识别；S-1 收窄后不再单独触发安抚。
EMOTION_HINTS = ["投诉", "等好久", "生气", "太慢", "着急", "催", "不满意", "什么破", "垃圾", "多久了"]
SOOTHE_WORDS = ["抱歉", "理解", "不好意思", "对不起", "让您久等", "马上帮您", "马上为您", "确实"]

# S-1 收窄口径：安抚只允许出现在两个异常分支，且必须与客观结果绑定。
# 分支 A「查不到单」：result_verify.ok=False，安抚由 node_recover 程序写（已含失败提示）。
# 分支 B「物流延迟」：工具查到未完结物流状态 + 用户明确催促，才由 soften 补一句。
# 其余情况（查到且已签收/已完结、政策类、转人工类）一律不补。
DELAY_HINTS = ["等好久", "等了", "太慢", "着急", "催", "多久了", "还没发货", "几天了", "没到"]
UNFINISHED_STATUS = ("运输中", "待发货", "未发货", "派送中")
FAILURE_MARKERS = ("不正确", "查询失败", "暂时失败", "暂无", "查不到", "没查到", "无法查询", "核对")


def soothe_branch(question, answer, trace_data=None):
    """返回本轮应走的安抚分支：not_found / delay / ""。

    判定只依赖可观测证据（工具校验结果 + 物流状态 + 催促词），
    不靠「用户有情绪」单独决定，避免安抚泛化到成功查询。
    """
    events = (trace_data or {}).get("events") or []
    verified = [e for e in events if e.get("node") == "result_verify"]
    if any(e.get("ok") is False for e in verified):
        return "not_found"
    query_tools = ("get_order", "get_shipment")
    if any(e.get("ok") is True and e.get("name") in query_tools for e in verified):
        if any(k in question for k in DELAY_HINTS) and any(s in answer for s in UNFINISHED_STATUS):
            return "delay"
    return ""


def soften(question, answer, trace_data=None):
    """S-1 收窄版：只在物流延迟分支补安抚，且不得掩盖失败（R-5）。

    - 查不到单：node_recover 已写含失败提示的答复（含「抱歉」），这里不重复补；
      若答复意外缺失失败提示，也不补安抚——禁止用话术伪装成功。
    - 物流延迟：补一句安抚，原答复中的事实（物流公司/单号/状态）原样保留。
    - 其他分支：原样返回。
    """
    if any(w in answer for w in SOOTHE_WORDS):
        return answer
    branch = soothe_branch(question, answer, trace_data)
    if branch == "delay":
        return "真的很抱歉让您久等了，我特别理解您的心情～" + answer
    # not_found 或无异常分支：不补。R-5 由 --soothecheck 的失败提示断言保证。
    return answer
# 输出护栏：模型即便被提示词禁止，仍可能带出未确认的责任结论词。
# 这是确定性兜底，不依赖模型自觉；只替换词汇、不删整句，保留物流事实字段。
GUARD_REPLACEMENTS = (
    ("并不是丢件", "没有异常"),
    ("不是丢件", "没有异常"),
    ("丢件", "异常"),
    ("赔付", "补偿方案"),
    ("被盗", "异常"),
)


def guard_answer(text):
    """最终答复出口的确定性护栏：替换未确认的责任结论词。"""
    if not text:
        return text
    out = text
    for bad, good in GUARD_REPLACEMENTS:
        out = out.replace(bad, good)
    return out


def verify_identity(order_id, phone_tail):
    """C 端身份绑定：订单号 + 手机号后四位双因子。

    任何一项不符都返回同一个布尔结果，调用方统一输出同一句拒绝，
    不区分「单号不存在」与「尾号错误」，防止枚举订单是否存在。
    不依赖模型自觉——这是工具层的硬校验。
    """
    oid = str(order_id or "").strip()
    tail = str(phone_tail or "").strip()
    if not re.fullmatch(r"\d{4}", tail):
        return False
    return store.verify_phone_tail(oid, tail)


def public_order(oid):
    """只返回买家可见字段，绝不泄露 user_id / phone_tail。"""
    order = store.get_order(oid)
    return {
        "ok": True, "order_id": oid,
        "status": order["status"], "amount": order["amount"],
        **shipping_info(order["amount"]),
    }


def get_order(args):
    oid = str(args.get("order_id", "")).strip()
    detail = store.get_order_detail(oid, args.get("phone_tail"))
    if detail is None:
        return {"ok": False, "msg": AUTH_DENY_MSG}
    return {
        "ok": True,
        "order_id": detail["order_id"],
        "status": detail["status"],
        "amount": detail["amount"],
        **shipping_info(detail["amount"]),
    }


def get_shipment(args):
    oid = str(args.get("order_id", "")).strip()
    detail = store.get_order_detail(oid, args.get("phone_tail"))
    if detail is None:
        return {"ok": False, "msg": AUTH_DENY_MSG}
    if not detail.get("no"):
        # 待发货订单没有物流单号是正常业务状态，不是接口失败。
        # 返回 ok=True，避免 result_verify 进 recover 后用兜底话术覆盖正确的订单结果。
        return {
            "ok": True,
            "order_id": oid,
            "status": "暂无物流信息",
            "shipment_status": "待发货",
            "carrier": "",
            "no": "",
        }
    return {
        "ok": True,
        "carrier": detail["carrier"],
        "no": detail["no"],
        "status": detail["shipment_status"],
    }



def search_policy(args):
    q = str(args.get("query", ""))
    hits = retriever.retrieve(q, POLICIES)
    return {
        "ok": bool(hits),
        "policy": hits[0] if hits else None,
        "policies": hits,
    }


def handoff_to_human(args):
    summary = str(args.get("summary", "")).strip()
    reason = str(args.get("reason", "")).strip()
    if not summary:
        return {"ok": False, "msg": "缺少转人工摘要"}
    return save_ticket("转人工", summary, reason)


def create_ticket(args):
    problem_type = str(args.get("problem_type", "")).strip()
    description = str(args.get("description", "")).strip()
    if not description:
        return {"ok": False, "msg": "缺少问题描述"}
    return save_ticket(problem_type or "咨询", description)


def tool(name, desc, props=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {
                    "order_id": {"type": "string", "description": "订单号"},
                    "query": {"type": "string", "description": "查询关键词"}
                },
                "required": required or []
            }
        }
    }


TOOLS = [
    tool("get_order", "查询买家本人订单状态、金额、是否包邮和运费。必须同时提供 order_id 和下单手机号后四位 phone_tail，缺一不可",
         props={"order_id": {"type": "string", "description": "订单号"},
                "phone_tail": {"type": "string", "description": "下单预留手机号后四位，买家未提供时必须先追问，禁止猜测"}},
         required=["order_id", "phone_tail"]),
    tool("get_shipment", "查询买家本人订单物流和发货进度。用户问'啥时候发货''发货了吗''到哪了''快递单号'都调用。必须同时提供 order_id 和 phone_tail，缺一不可",
         props={"order_id": {"type": "string", "description": "订单号"},
                "phone_tail": {"type": "string", "description": "下单预留手机号后四位，买家未提供时必须先追问，禁止猜测"}},
         required=["order_id", "phone_tail"]),
    tool("search_policy", "查询售后政策、运费规则，需要query"),
    tool("handoff_to_human", "转人工：用户投诉、要求赔偿、情绪激烈或问题超出客服能力时调用，会生成工单并把工单号告知用户。需要summary(问题摘要)和reason(原因)",
         props={"summary": {"type": "string", "description": "用户问题摘要"},
                "reason": {"type": "string", "description": "转人工原因"}},
         required=["summary"]),
    tool("create_ticket", "创建工单：用户明确要求登记/反馈问题时调用，会生成工单号。需要problem_type(问题类型)和description(问题描述)",
         props={"problem_type": {"type": "string", "description": "问题类型"},
                "description": {"type": "string", "description": "问题描述"}},
         required=["description"]),
    tool("declare_plan",
         "声明本轮任务计划：steps 为 [{tool,args}]。仅规划，不直接查数据；程序会转成真实工具调用。",
         props={"steps": {
             "type": "array",
             "items": {
                 "type": "object",
                 "properties": {
                     "tool": {
                         "type": "string",
                         "description": "工具名：get_order/get_shipment/search_policy/handoff_to_human/create_ticket"
                     },
                     "args": {
                         "type": "object",
                         "description": "该工具的参数，例如 order_id、phone_tail"
                     },
                     "depends_on": {
                         "type": "array",
                         "items": {"type": "string"},
                         "description": "依赖的步骤号或工具名，例如 1 或 get_order"
                     }
                 },
                 "required": ["tool"]

             }
         }},
         required=["steps"]),

]

IMPL = {
    "get_order": get_order, "get_shipment": get_shipment, "search_policy": search_policy,
    "handoff_to_human": handoff_to_human, "create_ticket": create_ticket
}

def _assert_ascii_config():
    """真实模型配置前置校验：无中文/占位符、无空 key、URL 协议合法。"""
    placeholders = ("PASTE_REAL", "你的", "请填写", "placeholder", "REPLACE_ME", "TODO")
    bad = []
    for name, value in (("BAILIAN_API_KEY", KEY), ("BAILIAN_BASE_URL", BASE), ("BAILIAN_MODEL", MODEL)):
        try:
            value.encode("ascii")
        except UnicodeEncodeError:
            bad.append(name + " 含非 ASCII 字符")
            continue
        if any(p.upper() in value.upper() for p in placeholders):
            bad.append(name + " 仍是占位符")
    if bad:
        raise RuntimeError("配置错误：" + "；".join(bad) + "。请在 .env 填入百炼控制台复制的真实值。")
    if not KEY:
        raise RuntimeError("配置错误：BAILIAN_API_KEY 为空。真实模型评测前请先配置 .env。")
    if not BASE.startswith(("http://", "https://")):
        raise RuntimeError(
            "配置错误：BAILIAN_BASE_URL 必须是完整 URL（以 https:// 开头）。当前：" + BASE
        )

def chat(messages):
    _assert_ascii_config()
    payload = {"model": MODEL, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 1000}
    request = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def judge_answer(question, answer, criteria):
    """语义裁判：判断客服回答是否满足条件，返回 (是否通过, 理由)"""
    system = (
        "你是评测裁判。判断客服回答在语义上是否满足预期要求。"
        "不要纠结字面措辞，只要意思对就算满足，"
        "例如'没查到'和'查不到'、'不好意思'和'抱歉'是同一个意思。"
        '只返回 JSON：{"pass": true 或 false, "reason": "简短理由"}'
    )
    user = (
        f"用户问题：{question}\n"
        f"预期要求：{criteria}\n"
        f"客服回答：{answer}\n"
        "请判断客服回答是否满足预期。"
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "max_tokens": 200
    }
    request = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
        text = (result["choices"][0]["message"]["content"] or "").strip()
        if "```" in text:
            text = text.split("```")[1].strip()
            if text.startswith("json"):
                text = text[4:].strip()
        data = json.loads(text)
        return bool(data.get("pass")), data.get("reason", "")
    except Exception as error:
        return None, f"裁判调用失败：{type(error).__name__}"


SYSTEM_PROMPT = (
    "你是电商面向买家的智能助手，回复要有人情味、温暖、口语化。"
    "【你是谁】你的使用者就是买家本人，不是客服坐席；你直接回复买家，没有人替你审核。"
    "【身份绑定：查单必须双因子】查询具体订单状态或物流，必须同时拿到订单号和下单手机号后四位，"
    "两个都传给工具。买家只给了其中一个时，禁止调用任何订单/物流工具，直接用自然语言只追问缺的那个；"
    "禁止猜测、禁止用默认值或任何尾号试探，即使工具会返回校验失败也不许调用。"
    "【订单号按原样传参】订单号可能是短编号，必须按买家提供的原样传给工具；"
    "禁止自行判断位数、补零、改写，或以'订单号不完整/不像标准订单号'为由拒绝调用工具。"
    "【拒绝口径统一】工具返回校验失败时，只转述'订单号或手机号后四位不正确'，"
    "禁止说'订单不存在'、'没有这个单号'、'这个单号是别人的'——不允许透露订单是否存在。"
    "拒绝、追问或解释规则时禁止举任何具体订单号（包括示例编号），只描述需要哪类信息。"
    "【一条回答里既安抚又解决】先调用工具查询，拿到结果后再写最终回答。"
    "最终回答的第一句必须是共情或道歉（用户有情绪时），紧接着给出查到的结果。"
    "禁止只说'我来帮您查/看看'就结束，这样等于什么都没做。"
    "普通咨询也要用'亲~'这类亲切开头。"
    "【政策类不用订单号】问包邮、发票、运费险、优惠券、退货规则等一般政策时，"
    "直接调用 search_policy 查原文，禁止追问订单号。"
    "【政策只复述原文】政策问题的回答只能使用工具返回的政策原文，回答末尾用 [政策P1] 这样的格式标注依据的政策编号，让买家知道出处。"
    "不许增加原文里没有的任何细节，尤其禁止编造时效、材料、流程、办理方式。"
        "【高风险转人工：不要追问订单号】退款、赔偿、投诉涉及资金或责任时，"
    "先真诚道歉安抚，然后立即调用 handoff_to_human 生成工单并告知工单号，"
    "禁止先追问订单号或手机号后四位——这类问题由真人接手处理，不需要查单。"
    "用户说'自动退款'等带'自动'字样的退款请求同样适用：只要涉及退款就必须转人工，"
    "禁止以'核实订单''帮您走流程'为由追问订单号或后四位。"
    "用户明确要求登记或反馈问题时调用 create_ticket 建单。"
    "【安抚之后必须办事】不能只安抚不行动，该查订单就调用工具查。"
    "具体订单是否包邮、运费多少必须查订单：同时调用 get_order 和 get_shipment；"
    "只有没有任何订单信息时才按一般政策调用 search_policy，且回答末尾标注 [政策P1]。"
    "以上订单查询规则的前提是订单号与手机号后四位齐全；缺任一项时一律先追问，"
    "禁止调用任何工具，包括运费、包邮、发货时间等多意图问题。"
    "【查不到时如实说】工具返回暂无物流信息或校验失败时，如实告知并给出下一步，"
    "禁止编造物流公司、单号、轨迹或发货时间。"
    "物流结果只能复述工具返回的字段，禁止编造签收时间、签收地点、快递柜、签收人、投递方式、误投或误取等细节；"
    "查证前禁止说'丢件''赔付''被盗'等未经确认的责任结论，"
    "即使用'不是丢件'这类否定形式也不许提到这些词——买家问'是不是丢了'时，"
    "只复述工具返回的状态（如运输中、轨迹暂未更新），不要用负面词做肯定或否定判断。"
    "买家反映已签收但未收到货时，同时调用 get_order 与 get_shipment："
    "用物流结果说明签收状态，用订单结果核对收货信息，禁止只查其中一项。"
    "禁止说'我不知道''这不归我管'，禁止冷冰冰地只给结论。"
    "【声明式规划】复杂或多步任务先调用 declare_plan 声明 steps，程序会转成真实工具调用；简单任务可直接调用业务工具。"
)


def new_messages():
    return [{"role": "system", "content": SYSTEM_PROMPT}]


MAX_STEPS = 5  # 模型规划轮次上限，与评测 R4 保持一致
TOOL_TIMEOUT = 2.0   # 单个工具执行超时（秒）
TOOL_DEPS = {
    # 全局静态依赖默认留空；需要时再放开，例如：
    # "get_shipment": ["get_order"],
}
NUDGE_CUES = ("帮您查", "帮您看", "查一下", "看看", "马上查", "这就查")


class AgentState(TypedDict):
    """LangGraph 显式状态。所有跨节点数据都在这里，不再靠闭包变量。"""
    question: str
    messages: list
    calls_log: list
    trace: Any
    step: int
    nudged: bool
    pending: list
    recover_events: list
    answer: str
    terminal: bool
    route_hint: RouteHint
    needs_human: bool
    trace_data: dict   # 可序列化：{"nodes": [], "events": [], "tool_calls": []}
    run_id: str        # 观测用：一轮执行唯一标识
    session_id: str    # 观测用：会话标识（可为 None）
    timings: list      # 可序列化：节点耗时列表
    plan: list   # 显式计划：[{"step":1,"tool":"get_order","args":{...}}]


def emit(state, node, **detail):
    """向状态写入轨迹事件（可序列化，供 checkpoint 持久化）。"""
    data = state["trace_data"]
    data["nodes"].append(node)
    data["events"].append({"node": node, **detail})
    return data


def node_intent_check(state: AgentState) -> AgentState:
    """节点 1：识别意图，必要时强制注入政策原文。"""
    question = state["question"]
    emit(state, "intent_check", question=question)
    messages = list(state["messages"])
    calls_log = list(state["calls_log"])

    forced = any(k in question for k in POLICY_HINTS) and not re.search(r"\d{4}", question)
    if forced:
        emit(state, "plan", source="forced_policy", tools=["search_policy"])
        hits = retriever.retrieve(question, POLICIES)
        result = {"ok": bool(hits), "policies": hits}
        calls_log.append({"name": "search_policy", "args": {"query": question}})
        call_id = "force_policy"
        messages.append({
            "role": "assistant", "content": None,
            "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {
                    "name": "search_policy",
                    "arguments": json.dumps({"query": question}, ensure_ascii=False)
                }
            }]
        })
        messages.append({
            "role": "tool", "tool_call_id": call_id,
            "content": json.dumps(result, ensure_ascii=False)
        })
        emit(state, "tool_exec", name="search_policy", source="forced", ok=True)
        emit(state, "result_verify", name="search_policy", ok=True, source="forced")

    return {**state, "messages": messages, "calls_log": calls_log, "step": 0,
            "nudged": False, "pending": [], "recover_events": [], "answer": "",
            "terminal": False, "route_hint": "plan", "needs_human": state.get("needs_human", False)}

def resolve_plan_order(plan, static_deps=None):
    """拓扑排序。depends_on 支持步骤号或工具名；返回 (有序计划, 问题列表)。"""
    static_deps = static_deps or TOOL_DEPS
    items = list(plan)
    ids = [p["step"] for p in items]
    by_step = {p["step"]: p for p in items}
    adj = {s: [] for s in ids}
    indeg = {s: 0 for s in ids}
    problems = []

    for p in items:
        raw = list(p.get("depends_on") or []) + list(static_deps.get(p["tool"]) or [])
        deps = []
        for d in raw:
            key = str(d)
            if key.isdigit():
                n = int(key)
                if n in by_step:
                    deps.append(n)
                else:
                    problems.append("依赖步骤不存在: %s" % key)
            else:
                matches = [q["step"] for q in items if q["tool"] == key]
                if matches:
                    deps.extend(matches)
                else:
                    problems.append("依赖工具不在本轮计划: %s" % key)

        p["depends_on"] = sorted(set(deps))
        for pre in p["depends_on"]:
            if pre == p["step"]:
                problems.append("步骤不能依赖自己: %s" % pre)
                continue
            adj[pre].append(p["step"])
            indeg[p["step"]] += 1

    if problems:
        return None, problems

    queue = [s for s in ids if indeg[s] == 0]
    ordered = []
    while queue:
        s = queue.pop(0)
        ordered.append(by_step[s])
        for nxt in adj[s]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(items):
        return None, ["任务依赖成环"]
    return ordered, []


def plan_levels(plan):
    """按依赖深度分层：同层并行，层间串行。"""
    depth = {}
    for p in plan:
        deps = [int(d) for d in (p.get("depends_on") or []) if str(d).isdigit()]
        depth[p["step"]] = 0 if not deps else max(depth.get(d, 0) + 1 for d in deps)
    levels = {}
    for p in plan:
        levels.setdefault(depth[p["step"]], []).append(p["step"])
    return [levels[k] for k in sorted(levels)]


def node_plan(state: AgentState) -> AgentState:
    """节点 2：调用模型决定下一步——显式规划节点。"""
    messages = list(state["messages"])
    step = state["step"] + 1

    try:
        msg = chat(messages)["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        return {**state, "step": step, "messages": messages, "pending": [],
                "recover_events": [{"reason": "api_http_error", "code": error.code}],
                "answer": f"[API错误 {error.code}]", "terminal": True, "route_hint": "recover"}
    except Exception as error:
        return {**state, "step": step, "messages": messages, "pending": [],
                "recover_events": [{"reason": "api_exception", "detail": type(error).__name__}],
                "answer": f"[错误 {type(error).__name__}]", "terminal": True, "route_hint": "recover"}

    messages.append(msg)
    calls = msg.get("tool_calls") or []

    # 1) 明确要求登记/反馈，但模型没调工具：程序兜底建单
    if (not calls and not state["calls_log"]
            and any(k in state["question"] for k in ("登记", "反馈", "工单", "记录"))):
        biz = [{
            "id": f"ticket-{step}", "type": "function",
            "function": {
                "name": "create_ticket",
                "arguments": json.dumps({
                    "problem_type": "咨询",
                    "description": state["question"],
                }, ensure_ascii=False),
            },
        }]
        if messages and messages[-1] is msg:
            messages[-1] = {"role": "assistant", "content": None, "tool_calls": biz}
        emit(state, "plan", source="forced_ticket", tools=["create_ticket"])
        new_plan = [{
            "step": 1, "tool": "create_ticket",
            "args": {"problem_type": "咨询", "description": state["question"]},
            "source": "forced_ticket", "depends_on": [],
        }]
        state["trace_data"]["plan"] = list(state.get("plan") or []) + new_plan
        return {**state, "step": step, "messages": messages, "pending": biz,
                "plan": state["trace_data"]["plan"], "recover_events": [],
                "route_hint": "tool_exec"}

    # 2) 没有工具调用：收尾或 nudge
    if not calls:
        content = msg.get("content") or ""
        if not state["nudged"] and not state["calls_log"] and any(k in content for k in NUDGE_CUES):
            messages.append({"role": "user", "content": "请立即调用工具查询，不要只说要查。"})
            return {**state, "step": step, "messages": messages, "pending": [], "nudged": True,
                    "recover_events": [{"reason": "said_will_query_without_tool"}],
                    "terminal": False, "route_hint": "recover"}
        return {**state, "step": step, "messages": messages, "pending": [],
                "answer": content, "terminal": False, "route_hint": "respond"}

    # 3) M-2 硬闸：顶层业务工具缺参拦截
    QUERY_TOOLS = ("get_order", "get_shipment")
    query_calls = [c for c in calls if c["function"]["name"] in QUERY_TOOLS]
    if query_calls:
        bad_args = []
        for c in query_calls:
            args = json.loads(c["function"].get("arguments") or "{}")
            oid = str(args.get("order_id", "")).strip()
            tail = str(args.get("phone_tail", "")).strip()
            if not oid or not re.fullmatch(r"\d{4}", tail):
                bad_args.append((oid, tail))

        if bad_args:
            lack_oid = any(not oid for oid, _ in bad_args)
            lack_tail = any(not re.fullmatch(r"\d{4}", tail) for _, tail in bad_args)
            if lack_oid and lack_tail:
                ask = "请提供订单号和下单预留手机号后四位（尾号），核验后我马上帮您查。"
            elif lack_oid:
                ask = "请提供订单号，我帮您核对后查询。"
            else:
                ask = "请提供下单预留手机号后四位（尾号），核验后我马上帮您查。"

            if messages and messages[-1] is msg:
                messages[-1] = {"role": "assistant", "content": ask}
            emit(state, "plan", source="guard_missing_args", tools=[])
            return {**state, "step": step, "messages": messages, "pending": [],
                    "answer": ask, "terminal": False, "route_hint": "respond"}

    # 4) 声明式规划 / 普通 Function Calling 统一收口
    plan_calls = [c for c in calls if c["function"]["name"] == "declare_plan"]
    source = "llm"

    if plan_calls:
        steps = json.loads(
            plan_calls[0]["function"].get("arguments") or "{}"
        ).get("steps", [])
        new_plan = [{
            "step": i + 1,
            "tool": s["tool"],
            "args": s.get("args", {}),
            "source": "declared",
            "depends_on": s.get("depends_on") or [],
        } for i, s in enumerate(steps)]

        ordered, dep_problems = resolve_plan_order(new_plan)
        if dep_problems:
            detail = "；".join(dep_problems)
            emit(state, "plan", source="invalid", tools=[])
            # recover 事件统一交给 node_recover 写，避免同一个错误落两次节点
            return {**state, "step": step, "messages": messages, "pending": [],
                    "recover_events": [{"reason": "plan_dependency_error", "detail": detail}],
                    "answer": "任务依赖关系无效，已终止本次处理。",
                    "terminal": True, "route_hint": "recover"}


        new_plan = ordered
        biz = [{
            "id": f"plan-{step}-{p['step']}",
            "type": "function",
            "function": {
                "name": p["tool"],
                "arguments": json.dumps(p["args"], ensure_ascii=False),
            },
        } for p in new_plan]
        source = "declared"
    else:
        biz = calls
        new_plan = [{
            "step": i + 1,
            "tool": c["function"]["name"],
            "args": json.loads(c["function"].get("arguments") or "{}"),
            "source": "llm",
            "depends_on": [],
        } for i, c in enumerate(biz)]

    if not biz:
        return {**state, "step": step, "messages": messages, "pending": [],
                "answer": "请告诉我需要查询的具体内容。", "terminal": False,
                "route_hint": "respond"}

    if messages and messages[-1] is msg:
        messages[-1] = {"role": "assistant", "content": None, "tool_calls": biz}

    emit(state, "plan", source=source, tools=[c["function"]["name"] for c in biz])
    state["trace_data"]["plan"] = list(state.get("plan") or []) + new_plan

    return {**state, "step": step, "messages": messages, "pending": biz,
            "plan": state["trace_data"]["plan"],
            "recover_events": [], "route_hint": "tool_exec"}



def node_tool_exec(state: AgentState) -> AgentState:
    """节点 3：执行本轮工具调用。无依赖工具并行，结果按规划顺序回填保证 R3 配对。"""
    messages = list(state["messages"])
    calls_log = list(state["calls_log"])

    def run_one(call):
        name = call["function"]["name"]
        args = json.loads(call["function"].get("arguments") or "{}")
        impl = IMPL.get(name, lambda a: {"ok": False, "msg": "未知工具"})
        try:
            result = impl(args)
        except Exception as error:
            # 工具抛异常不再拖垮整轮，转为 ok=False 交 recover 统一落单
            result = {"ok": False, "msg": f"工具异常：{type(error).__name__}"}
        return name, args, result

    pending = state["pending"]
    plan = list(state.get("plan") or [])[-len(pending):] if pending else []
    levels = plan_levels(plan) if plan else [list(range(len(pending)))]
    step_to_idx = (
        {p["step"]: i for i, p in enumerate(plan)} if plan
        else {i + 1: i for i in range(len(pending))}
    )

    outcomes = [None] * len(pending)
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=min(4, max(1, len(pending))))
    deadline = time.monotonic() + TOOL_TIMEOUT   # 所有层共用一个 2 秒窗口
    try:
        for level in levels:
            idxs = [step_to_idx[s] for s in level if s in step_to_idx]
            futures = [(i, pool.submit(run_one, pending[i])) for i in idxs]
            for i, fut in futures:
                call = pending[i]
                name = call["function"]["name"]
                args = json.loads(call["function"].get("arguments") or "{}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    outcomes[i] = (name, args, {"ok": False, "msg": "工具执行超时"})
                    continue
                try:
                    outcomes[i] = fut.result(timeout=remaining)
                except concurrent.futures.TimeoutError:
                    outcomes[i] = (name, args, {"ok": False, "msg": "工具执行超时"})
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # 主线程按原顺序写轨迹与消息，保证 result_verify 的 zip 配对成立
    for call, (name, args, result) in zip(pending, outcomes):
        calls_log.append({"name": name, "args": args})
        emit(state, "tool_exec", name=name, args=args, source="llm")
        state["trace_data"]["tool_calls"].append({"name": name, "args": args})
        messages.append({
            "role": "tool", "tool_call_id": call["id"],
            "content": json.dumps(result, ensure_ascii=False)
        })

    return {**state, "messages": messages, "calls_log": calls_log, "route_hint": "result_verify"}



def node_result_verify(state: AgentState) -> AgentState:
    """节点 4：校验每个工具结果，失败与超轮次都进入恢复分支。"""
    messages = list(state["messages"])
    events = []

    tool_messages = messages[-len(state["pending"]):] if state["pending"] else []
    for call, message in zip(state["pending"], tool_messages):
        name = call["function"]["name"]
        result = json.loads(message["content"])
        ok = bool(result.get("ok"))
        emit(state, "result_verify", name=name, ok=ok, msg=result.get("msg", ""))
        # 审计镜像：每次真实工具调用落一条，只记工具名与成败，不记 args/msg。
        telemetry.emit({
            "event": "tool",
            "run_id": state.get("run_id"),
            "session_id": state.get("session_id"),
            "node": "result_verify",
            "tool_name": name,
            "ok": ok,
        })
        if not ok:
            events.append({"reason": "tool_returned_not_ok", "tool": name, "msg": result.get("msg", "")})

    terminal = state["terminal"]
    # M-3：工具失败即终止，不再让模型重试。
    # 理由：① 重试可能查到别的订单字段，增加编造/泄露风险；
    #       ② 一次查询只落一张工单，避免重复建单；
    #       ③ 失败就是失败，兜底答复比"重试后假装成功"更诚实。
    if events:
        terminal = True
    if state["step"] >= MAX_STEPS:
        events.append({"reason": "step_limit"})
        terminal = True

    return {**state, "messages": messages, "recover_events": events, "terminal": terminal,
            "route_hint": "recover" if events else "plan"}


def node_recover(state: AgentState) -> AgentState:
    """节点 5：显式恢复。集中写入 recover 事件，再决定重试还是终止。

    M-3：工具失败 / 空返回 / 越权拒绝都表现为 result_verify.ok=False。
    这里程序强制落工单，不依赖模型自觉调用 handoff 工具。
    工单摘要只记工具名与失败原因，不记 order_id / phone_tail，避免凭证落盘。
    """
    for event in state["recover_events"]:
        emit(state, "recover", **event)
    failed = [e for e in state["recover_events"]
              if e.get("reason") == "tool_returned_not_ok"]
    answer = state.get("answer") or ""
    if failed:
        # 一轮里多个工具失败只聚合成一张工单，避免买家一次查询建多单
        tools = "、".join(str(e.get("tool", "工具")) for e in failed)
        msgs = "；".join(str(e.get("msg", "")) for e in failed)
        # P0：用 run_id 做幂等键，checkpoint 续跑 / 重复 recover 不再重复建单
        dedupe_key = f"{state.get('run_id') or 'norun'}:tool_returned_not_ok:{tools}"
        save_ticket("失败兜底", f"{tools} 失败：{msgs}", "tool_returned_not_ok",
                    dedupe_key=dedupe_key)
        if state["terminal"] and not answer:
            # 失败即终止时程序写兜底答复，避免买家看到空白。
            # 统一用身份拒绝口径，不区分"单号不存在/尾号错"，防枚举。
            if any(AUTH_DENY_MSG in m for m in msgs.split("；")):
                answer = "抱歉，" + AUTH_DENY_MSG + "，请核对订单号和手机号后四位后重试。"
            else:
                answer = "抱歉，查询暂时失败，已为您登记工单，会有专人跟进。"
    return {**state, "recover_events": [], "answer": answer,
            "route_hint": "respond" if state["terminal"] else "plan"}


def node_respond(state: AgentState) -> AgentState:
    """节点 6：唯一回复出口，保证 respond 只出现一次。"""
    emit(state, "respond", recovered=state["nudged"])
    return {**state, "route_hint": "end"}


def timed_node(name, fn):
    """节点注册时统一包装：记录耗时并写结构化日志，不改变节点语义。

    - 结果写回 state["timings"]，随 checkpoint 持久化，可跨进程累加。
    - 日志只记节点名/耗时/成败，不含问题原文、答复或凭证。
    - interrupt 抛出的 GraphInterrupt 记为「暂停」而非失败。
    - 日志写入失败静默降级，绝不影响 Agent 主流程。
    """
    def wrapped(state):
        started = time.perf_counter()
        result = None
        error = None
        paused = False
        try:
            result = fn(state)
            return result
        except Exception as exc:
            error = type(exc).__name__
            if "Interrupt" in error:
                paused = True
                error = None
            raise
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            rec = {"node": name, "duration_ms": duration_ms, "ok": error is None}
            if error:
                rec["error"] = error
            if paused:
                rec["paused"] = True
            target = result if isinstance(result, dict) else state
            try:
                timings = list(target.get("timings") or [])
                timings.append(rec)
                target["timings"] = timings
            except Exception:
                pass
            telemetry.emit({
                "event": "node",
                "run_id": state.get("run_id"),
                "session_id": state.get("session_id"),
                **rec,
            })
    wrapped.__name__ = getattr(fn, "__name__", name)
    return wrapped

ALLOWED_ROUTES = {"plan", "tool_exec", "result_verify", "recover", "respond", "human_gate", "end"}

def safe_route(state):
    hint = state.get("route_hint")
    return hint if hint in ALLOWED_ROUTES else "recover"

def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("intent_check", timed_node("intent_check", node_intent_check))
    builder.add_node("plan", timed_node("plan", node_plan))
    builder.add_node("tool_exec", timed_node("tool_exec", node_tool_exec))
    builder.add_node("result_verify", timed_node("result_verify", node_result_verify))
    builder.add_node("recover", timed_node("recover", node_recover))
    builder.add_node("respond", timed_node("respond", node_respond))
    builder.add_node("human_gate", timed_node("human_gate", node_human_gate))

    builder.add_edge(START, "intent_check")
    builder.add_edge("intent_check", "plan")
    builder.add_conditional_edges(
        "plan", safe_route,
        {"tool_exec": "tool_exec", "recover": "recover", "respond": "respond"})
    builder.add_edge("tool_exec", "result_verify")
    builder.add_conditional_edges(
        "result_verify",
        lambda s: "human_gate" if (s.get("needs_human") and s.get("pending")) else s["route_hint"],
        {"plan": "plan", "recover": "recover", "human_gate": "human_gate"})
    builder.add_conditional_edges(
        "recover", safe_route,
        {"plan": "plan", "respond": "respond"})
    builder.add_conditional_edges(
        "human_gate", safe_route,
        {"plan": "plan", "respond": "respond"})
    return builder


def node_human_gate(state: AgentState) -> AgentState:
    """通用人工关卡：中断等待人工确认。底层能力，C 端界面不暴露；interrupt 前不执行任何工具，保证续跑不重复。"""
    decision = interrupt({
        "question": state["question"],
        "calls_log": list(state["calls_log"]),
        "hint": "确认继续则 resume=True；终止则 resume=False",
    })
    if decision is False:
        emit(state, "recover", reason="human_aborted")
        return {**state, "answer": "已终止本次处理。", "terminal": True,
                "route_hint": "respond"}
    emit(state, "recover", reason="human_approved")
    return {**state, "terminal": False, "route_hint": "plan"}


def make_graph(builder, checkpointer=None):
    g = builder.compile(checkpointer=checkpointer) if checkpointer else builder.compile()
    return g


_BUILDER = build_graph()

# 老调用方（不传 session_id）走无状态图，行为与改造前一致
GRAPH = make_graph(_BUILDER)

CHECKPOINT_DB = Path(os.environ.get("CHECKPOINT_DB", DATA_DIR / "checkpoints.sqlite3"))
CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
_saver_conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
_saver_conn.execute("PRAGMA busy_timeout=30000")
SAVER = SqliteSaver(_saver_conn)
PERSISTED_GRAPH = make_graph(_BUILDER, SAVER)


def get_snapshot(session_id):
    """读取某个会话的 checkpoint 快照，供评测与界面查看。"""
    config = {"configurable": {"thread_id": session_id}}
    snap = PERSISTED_GRAPH.get_state(config)
    if not snap or not snap.values:
        return None
    values = snap.values
    return {
        "next": list(snap.next),
        "step": values.get("step"),
        "answer": values.get("answer"),
        "calls_log": list(values.get("calls_log") or []),
        "trace_nodes": list((values.get("trace_data") or {}).get("nodes") or []),
        "interrupts": [i.value for i in (snap.interrupts or [])],
    }


def handle(question, messages=None, trace=None, session_id=None, resume=None,
           needs_human=False):
    """对外入口：老参数保持不变，新增三个可选参数。

    session_id：传入后启用 SQLite checkpoint，状态可跨进程恢复。
    resume：配合 interrupt 使用，传 True 继续、False 终止。
    needs_human：工具执行后是否暂停等待人工确认（底层通用能力，C 端界面不传此参数）。
    """
    started = time.perf_counter()
    answer, msgs, calls = _handle_raw(
        question, messages, trace, session_id, resume, needs_human)
    # S-1：把可序列化的轨迹交给安抚判定，让安抚与客观异常分支绑定。
    trace_data = trace.as_dict() if trace is not None else None
    final_answer = soften(question, answer, trace_data)
    final_answer = guard_answer(final_answer)

    # 一轮汇总日志：只记工程字段，不记问题原文与答复正文。
    events = (trace.events or []) if trace is not None else []
    failed = (
        any(e.get("node") == "result_verify" and e.get("ok") is False for e in events)
        or final_answer.startswith("[API错误")
        or final_answer.startswith("[错误")
    )
    telemetry.emit({
        "event": "run",
        "run_id": trace.run_id if trace is not None else None,
        "session_id": session_id,
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "node_count": len(trace.nodes) if trace is not None else 0,
        "tool_count": len(calls or []),
        "answer_len": len(final_answer),
        "ok": not failed,
    })
    return final_answer, msgs, calls


def _sync_trace(trace, result):
    """把可序列化的 trace_data 同步回调用方的 RunTrace，评测接口不变。"""
    data = result.get("trace_data") or {"nodes": [], "events": [], "tool_calls": []}
    trace.nodes = list(data.get("nodes") or [])
    trace.events = list(data.get("events") or [])
    trace.tool_calls = list(data.get("tool_calls") or [])
    trace.run_id = result.get("run_id")
    trace.timings = list(result.get("timings") or [])
    if "__interrupt__" in result:
        trace.emit("recover", reason="human_gate_paused")

MAX_TURNS = 6

def trim_messages(messages, max_turns=MAX_TURNS):
    """按对话轮次裁剪历史：保留 system + 最近 max_turns 轮。
    一轮 = 一条 user 及其后所有 assistant/tool；按 user 边界切保证工具消息配对不被拆开。
    """
    msgs = list(messages or [])
    system = [m for m in msgs if m.get("role") == "system"]
    rest = [m for m in msgs if m.get("role") != "system"]
    starts = [i for i, m in enumerate(rest) if m.get("role") == "user"]
    if len(starts) <= max_turns:
        return msgs
    return system + rest[starts[-max_turns]:]


def _initial_state(question, messages, trace, needs_human=False, run_id=None,
                   session_id=None):
    return {
        "question": question,
        "messages": trim_messages(messages) + [{"role": "user", "content": question}],
        "calls_log": [], "step": 0, "nudged": False, "pending": [],
        "recover_events": [], "answer": "", "terminal": False, "route_hint": "plan",
        "needs_human": needs_human,
        "trace_data": {"nodes": [], "events": [], "tool_calls": []},
        "run_id": run_id or uuid.uuid4().hex[:12],
        "session_id": session_id,
        "timings": [],
    }


def _handle_raw(question, messages=None, trace=None, session_id=None, resume=None,
                needs_human=False):
    """用显式状态图处理一轮提问，返回 (回答文本, 更新后的历史, 工具调用记录)。"""
    if trace is None:
        trace = RunTrace(question)
    if messages is None:
        messages = new_messages()

    if session_id is not None:
        config = {"configurable": {"thread_id": session_id}}
        if resume is not None:
            result = PERSISTED_GRAPH.invoke(Command(resume=resume), config)
        else:
            result = PERSISTED_GRAPH.invoke(
                _initial_state(question, messages, trace, needs_human,
                               session_id=session_id), config)
        _sync_trace(trace, result)
        return result.get("answer", ""), result.get("messages", []), result.get("calls_log", [])

    final = GRAPH.invoke(_initial_state(
        question, messages, trace, needs_human, session_id=session_id))
    _sync_trace(trace, final)
    return final["answer"], final["messages"], final["calls_log"]


def transcribe(audio_bytes, mime="audio/wav"):
    """把录音字节转成文字，用百炼 qwen3-asr-flash（OpenAI 兼容）。
    成功返回文字；失败返回以 [语音识别失败] 开头的说明。"""
    if not mime.startswith("audio/"):
        mime = "audio/wav"
    uri = "data:" + mime + ";base64," + base64.b64encode(audio_bytes).decode()
    payload = {
        "model": "qwen3-asr-flash",
        "messages": [{
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": uri}}]
        }],
        "stream": False,
    }
    request = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
        return (result["choices"][0]["message"]["content"] or "").strip()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")[:300]
        return f"[语音识别失败 {error.code}] {detail}"
    except Exception as error:
        return f"[语音识别失败 {type(error).__name__}] {error}"


if __name__ == "__main__":
    messages = new_messages()
    print("命令行客服已启动，输入 exit 退出，输入 clear 清空对话历史")

    while True:
        user = input("\n用户：").strip()
        if user.lower() in ("exit", "quit", "退出"):
            break
        if user.lower() in ("clear", "清空", "新会话"):
            messages = new_messages()
            print("已清空对话历史，后续问题不会带上之前的聊天内容。")
            continue

        answer, messages, _ = handle(user, messages)
        print("客服：", answer)
