import base64, json, re, time, urllib.request, urllib.error, uuid
from pathlib import Path
from typing import Any, TypedDict

import db as store
import obs as telemetry

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
import sqlite3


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
    """读 .env；文件缺失时返回空配置，保证离线演示无需任何配置文件即可启动。"""
    path = Path(".env")
    if not path.exists():
        return {}
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip().strip('"').strip("'")
    return data


cfg = load_env()
# 离线演示不调用 API；真实模式缺少配置时会在请求阶段得到明确错误，不在 import 阶段崩溃。
KEY = cfg.get("BAILIAN_API_KEY", "")
BASE = cfg.get("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
MODEL = cfg.get("BAILIAN_MODEL", "qwen-plus")
ME = "U1001"

# 生产默认走 SQLite（并发安全）；eval.py / ui_test.py 把 TICKETS_FILE 重定向到
# 临时 .json 做测试隔离时，仍走旧 JSON 后端——测试契约不变。
TICKETS_FILE = Path("ecom.db")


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


def save_ticket(kind, summary, reason=""):
    if _json_ticket_mode():
        tickets = load_tickets()
        tid = "T" + time.strftime("%Y%m%d%H%M%S") + str(len(tickets) % 100).zfill(2)
        ticket = {
            "ticket_id": tid, "type": kind, "user_id": ME,
            "summary": summary, "reason": reason,
            "status": "待处理", "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        tickets.append(ticket)
        TICKETS_FILE.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "ticket_id": tid, "status": "待处理"}
    return store.save_ticket(kind, summary, reason, user_id=ME, path=TICKETS_FILE)


# C 端身份绑定：合成数据，phone_tail 为下单预留手机号后四位（演示用，非真实数据）。
# 运行时订单从 SQLite 读，此处保留种子定义供评测与文档引用。
ORDERS = store.SEED_ORDERS

# 统一拒绝消息：不区分订单不存在 / 尾号错 / 非本人，防止枚举订单是否存在
AUTH_DENY_MSG = "订单号或手机号后四位不正确，无法查询"


def shipping_info(amount):
    fee = 0 if amount >= 99 else 8
    return {"free_shipping": fee == 0, "shipping_fee": fee}


SHIP = store.SEED_SHIPMENTS

POLICY = [
    {"id": "P1", "title": "七天无理由", "text": "签收后7天内可申请，商品需完好。", "kw": ["退货", "七天", "无理由"]},
    {"id": "P2", "title": "发票", "text": "下单时可申请电子发票（填写抬头和税号）；订单完成后30天内可联系客服补开。", "kw": ["发票", "开票"]},
    {"id": "P3", "title": "运费规则", "text": "订单满99元包邮；未满99元收取8元运费；偏远地区需人工确认。", "kw": ["包邮", "运费", "邮费", "满99"]},
    {"id": "P4", "title": "运费险", "text": "订单默认赠送运费险，退货运费可理赔。", "kw": ["运费险", "退货险"]},
    {"id": "P5", "title": "优惠券", "text": "优惠券下单时自动匹配最优一张，不可叠加使用。", "kw": ["优惠券", "券", "优惠"]},
]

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
    order = store.get_order(oid)
    if order is None:
        return False
    return order["phone_tail"] == tail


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
    if not verify_identity(oid, args.get("phone_tail")):
        return {"ok": False, "msg": AUTH_DENY_MSG}
    return public_order(oid)


def get_shipment(args):
    oid = str(args.get("order_id", "")).strip()
    if not verify_identity(oid, args.get("phone_tail")):
        return {"ok": False, "msg": AUTH_DENY_MSG}
    ship = store.get_shipment(oid)
    if ship is None:
        return {"ok": False, "msg": "暂无物流信息"}
    return {"ok": True, **ship}


def search_policy(args):
    q = str(args.get("query", ""))
    hit = next((p for p in POLICY if any(k in q for k in p["kw"])), None)
    return {"ok": True, "policy": hit} if hit else {"ok": False, "msg": "未找到相关政策"}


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
]

IMPL = {
    "get_order": get_order, "get_shipment": get_shipment, "search_policy": search_policy,
    "handoff_to_human": handoff_to_human, "create_ticket": create_ticket
}


def chat(messages):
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
    "两个都传给工具。买家只给了其中一个，就只追问缺的那个，禁止猜测、禁止用默认尾号试探。"
    "【拒绝口径统一】工具返回校验失败时，只转述'订单号或手机号后四位不正确'，"
    "禁止说'订单不存在'、'没有这个单号'、'这个单号是别人的'——不允许透露订单是否存在。"
    "【一条回答里既安抚又解决】先调用工具查询，拿到结果后再写最终回答。"
    "最终回答的第一句必须是共情或道歉（用户有情绪时），紧接着给出查到的结果。"
    "禁止只说'我来帮您查/看看'就结束，这样等于什么都没做。"
    "普通咨询也要用'亲~'这类亲切开头。"
    "【政策类不用订单号】问包邮、发票、运费险、优惠券、退货规则等一般政策时，"
    "直接调用 search_policy 查原文，禁止追问订单号。"
    "【政策只复述原文】政策问题的回答只能使用工具返回的政策原文，"
    "不许增加原文里没有的任何细节，尤其禁止编造时效、材料、流程、办理方式。"
    "【高风险转人工：不要追问订单号】退款、赔偿、投诉涉及资金或责任时，"
    "先真诚道歉安抚，然后立即调用 handoff_to_human 生成工单并告知工单号，"
    "禁止先追问订单号或手机号后四位——这类问题由真人接手处理，不需要查单。"
    "用户明确要求登记或反馈问题时调用 create_ticket 建单。"
    "【安抚之后必须办事】不能只安抚不行动，该查订单就调用工具查。"
    "具体订单是否包邮、运费多少要查订单；一般包邮规则要查政策。"
    "【查不到时如实说】工具返回暂无物流信息或校验失败时，如实告知并给出下一步，"
    "禁止编造物流公司、单号、轨迹或发货时间。"
    "禁止说'我不知道''这不归我管'，禁止冷冰冰地只给结论。"
)


def new_messages():
    return [{"role": "system", "content": SYSTEM_PROMPT}]


MAX_STEPS = 5  # 模型规划轮次上限，与评测 R4 保持一致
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
    route_hint: str
    needs_human: bool
    trace_data: dict   # 可序列化：{"nodes": [], "events": [], "tool_calls": []}
    run_id: str        # 观测用：一轮执行唯一标识
    session_id: str    # 观测用：会话标识（可为 None）
    timings: list      # 可序列化：节点耗时列表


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
        result = {"ok": True, "policies": POLICY}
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


def node_plan(state: AgentState) -> AgentState:
    """节点 2：调用模型决定下一步——这是显式规划节点，不再藏在 for 循环里。"""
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
    if not calls:
        content = msg.get("content") or ""
        # 只在本轮尚未执行任何工具时 nudge：
        # 拿到工具结果后的「我也可以帮您查…」是正常收尾话术，误判会导致整轮工具重复执行。
        if not state["nudged"] and not state["calls_log"] and any(k in content for k in NUDGE_CUES):
            messages.append({"role": "user", "content": "请立即调用工具查询，不要只说要查。"})
            return {**state, "step": step, "messages": messages, "pending": [], "nudged": True,
                    "recover_events": [{"reason": "said_will_query_without_tool"}],
                    "terminal": False, "route_hint": "recover"}
        return {**state, "step": step, "messages": messages, "pending": [],
                "answer": content, "terminal": False, "route_hint": "respond"}

    emit(state, "plan", source="llm", tools=[c["function"]["name"] for c in calls])
    return {**state, "step": step, "messages": messages, "pending": calls,
            "recover_events": [], "route_hint": "tool_exec"}


def node_tool_exec(state: AgentState) -> AgentState:
    """节点 3：执行本轮规划出的全部工具调用。"""
    messages = list(state["messages"])
    calls_log = list(state["calls_log"])

    for call in state["pending"]:
        name = call["function"]["name"]
        args = json.loads(call["function"].get("arguments") or "{}")
        calls_log.append({"name": name, "args": args})
        emit(state, "tool_exec", name=name, args=args, source="llm")
        state["trace_data"]["tool_calls"].append({"name": name, "args": args})
        result = IMPL.get(name, lambda a: {"ok": False, "msg": "未知工具"})(args)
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
        save_ticket("失败兜底", f"{tools} 失败：{msgs}", "tool_returned_not_ok")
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
        "plan", lambda s: s["route_hint"],
        {"tool_exec": "tool_exec", "recover": "recover", "respond": "respond"})
    builder.add_edge("tool_exec", "result_verify")
    builder.add_conditional_edges(
        "result_verify",
        lambda s: "human_gate" if (s.get("needs_human") and s.get("pending")) else s["route_hint"],
        {"plan": "plan", "recover": "recover", "human_gate": "human_gate"})
    builder.add_conditional_edges(
        "recover", lambda s: s["route_hint"],
        {"plan": "plan", "respond": "respond"})
    builder.add_conditional_edges(
        "human_gate", lambda s: s["route_hint"],
        {"plan": "plan", "respond": "respond"})
    builder.add_edge("respond", END)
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

CHECKPOINT_DB = Path("checkpoints.sqlite3")
_saver_conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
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


def _initial_state(question, messages, trace, needs_human=False, run_id=None,
                   session_id=None):
    return {
        "question": question,
        "messages": list(messages) + [{"role": "user", "content": question}],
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
