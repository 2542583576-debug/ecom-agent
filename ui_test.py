"""买家助手的端到端验收（S-2 六条标准）。

用 Streamlit AppTest 驱动真实 app.py + 真实 LangGraph 状态图，
只把模型调用替换为假函数，不调用 API、不产生费用。

运行：python ui_test.py
"""

import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

import agent

APP_PATH = str(Path(__file__).parent / "app.py")
RUN_TIMEOUT = 20


def content_msg(text):
    return {"choices": [{"message": {
        "role": "assistant", "content": text, "tool_calls": None,
    }}]}


def tool_call(name, args, call_id="fake_call_1"):
    return {"choices": [{"message": {
        "role": "assistant", "content": "",
        "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": __import__("json").dumps(args)},
        }],
    }}]}


class FakeChat:
    """按问题内容分流：追问尾号 / 带双因子查询 / 转人工落单。"""

    def __init__(self):
        self.calls = 0
        self.last_question = ""

    def __call__(self, messages, **kwargs):
        user_question = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_question = str(message.get("content") or "")
                break
        self.last_question = user_question
        self.calls += 1

        if "投诉" in user_question or "转人工" in user_question:
            if self.calls == 1:
                return tool_call("handoff_to_human", {
                    "summary": "买家投诉待处理", "reason": "演示转人工"})
            return content_msg("已为您登记工单 T20261129001，会有专人跟进。")

        tail_match = re.search(r"尾号\s*(\d{4})", user_question)
        if not tail_match:
            return content_msg("请提供手机号后四位以便核验身份。")

        order_match = re.search(r"(\d{4})", user_question)
        order_id = order_match.group(1) if order_match else "1001"
        if self.calls == 1:
            return tool_call("get_shipment", {
                "order_id": order_id,
                "phone_tail": tail_match.group(1),
            })
        return content_msg("订单已发货，顺丰运输中。")


def setup_runtime(tmp_dir):
    """把持久化图与工单文件指向临时目录，替换模型调用。"""
    conn = sqlite3.connect(str(Path(tmp_dir) / "ui.sqlite3"), check_same_thread=False)
    saver = agent.SqliteSaver(conn)
    agent.SAVER = saver
    agent.PERSISTED_GRAPH = agent.make_graph(agent._BUILDER, saver)
    agent.TICKETS_FILE = Path(tmp_dir) / "tickets.json"
    fake = FakeChat()
    agent.chat = fake
    return fake, conn


def run(at):
    return at.run(timeout=RUN_TIMEOUT)


def ask(at, question):
    """走真实输入路径（chat_input 回车发送），确保用户消息进入对话历史。"""
    at.chat_input[0].set_value(question).run(timeout=RUN_TIMEOUT)
    return at


def find_button(at, label):
    for button in at.button:
        if button.label == label:
            return button
    return None


def all_text(at):
    parts = []
    for attr in ("markdown", "caption", "subheader", "warning", "button", "text_input"):
        for element in getattr(at, attr, []):
            parts.append(str(getattr(element, "value", "")))
    return "\n".join(parts)


def json_payloads(at):
    return [str(getattr(e, "value", "")) for e in at.json]


def uicheck():
    checks = []
    original_chat = agent.chat
    original_saver = agent.SAVER
    original_graph = agent.PERSISTED_GRAPH
    original_tickets = agent.TICKETS_FILE
    tmp_dir = tempfile.mkdtemp()
    conn = None

    try:
        fake, conn = setup_runtime(tmp_dir)

        # --- UI-2：只给单号 → 追问尾号，且未调用工具 ---
        at = run(AppTest.from_file(APP_PATH))
        # 原 20 项针对真实模型路径：显式切到真实模式，交给 setup_runtime 的 FakeChat
        at.radio[0].set_value("真实模型（需百炼余额）").run(timeout=RUN_TIMEOUT)
        fake.calls = 0
        ask(at, "查订单1001")

        checks.append(("UI-2 只给单号时助手追问尾号",
                       "请提供手机号后四位" in all_text(at)))
        checks.append(("UI-2 追问时未调用工具",
                       len(at.session_state["last_calls"]) == 0))

        # --- UI-2：单号 + 尾号 → 查询成功，两条消息都在气泡里 ---
        fake.calls = 0
        ask(at, "订单1001尾号8823到哪了")

        page = all_text(at)
        checks.append(("UI-2 补齐尾号后查询成功", "订单已发货" in page))
        calls = at.session_state["last_calls"]
        checks.append(("UI-2 工具入参含订单号与后四位",
                       len(calls) == 1
                       and calls[0]["args"].get("order_id") == "1001"
                       and calls[0]["args"].get("phone_tail") == "8823"))
        checks.append(("UI-2 追问与答复都在对话气泡中",
                       "请提供手机号后四位" in page and "订单已发货" in page
                       and len(at.chat_message) >= 4))

        # --- UI-1：买家对话形态，无坐席术语 ---
        source = Path(APP_PATH).read_text(encoding="utf-8")
        checks.append(("UI-1 含对话气泡", len(at.chat_message) >= 4))
        checks.append(("UI-1 含输入框", len(at.chat_input) >= 1))
        checks.append(("UI-1 输入框支持回车发送", "st.chat_input" in source))
        forbidden = ("坐席", "草稿", "工单记录", "执行查询")
        checks.append(("UI-1 页面无坐席术语",
                       not any(term in page for term in forbidden)))

        # --- UI-4：演示视角证据默认可见，且凭证脱敏 ---
        checks.append(("UI-4 演示视角节点轨迹默认可见",
                       "节点轨迹" in page and "node-chip" in page))
        checks.append(("UI-4 演示视角工具详情默认可见",
                       "工具调用详情" in page and len(at.json) >= 2))
        payloads = json_payloads(at)
        checks.append(("UI-4 证据面板不泄露手机号后四位",
                       all("8823" not in p for p in payloads)))

        # --- UI-4：切到买家视角，证据区不渲染，对话内容不变 ---
        # radio[0]=运行模式，radio[1]=视角（顶部新增运行模式后索引后移）
        at.radio[1].set_value("买家视角").run(timeout=RUN_TIMEOUT)
        buyer_page = all_text(at)
        checks.append(("UI-4 买家视角不渲染证据区",
                       "节点轨迹" not in buyer_page
                       and "工具调用详情" not in buyer_page))
        checks.append(("UI-4 切换视角后对话内容不变",
                       "订单已发货" in buyer_page
                       and len(at.chat_message) >= 4))

        # --- UI-3：确认关卡移除 ---
        source = Path(APP_PATH).read_text(encoding="utf-8")
        checks.append(("UI-3 无确认/终止按钮",
                       find_button(at, "确认继续") is None
                       and find_button(at, "终止处理") is None))
        checks.append(("UI-3 无人工确认开关",
                       "人工确认关卡" not in buyer_page))
        checks.append(("UI-3 源码不传 needs_human=True",
                       "needs_human=True" not in source))

        # --- UI-5：转人工后台化，工单号进对话，主区无工单列表 ---
        at2 = run(AppTest.from_file(APP_PATH))
        at2.radio[0].set_value("真实模型（需百炼余额）").run(timeout=RUN_TIMEOUT)
        fake.calls = 0
        ask(at2, "我要投诉，转人工")

        ticket_page = all_text(at2)
        checks.append(("UI-5 转人工后工单号出现在对话中",
                       bool(re.search(r"T\d{6,}", ticket_page))))
        checks.append(("UI-5 主区无工单列表",
                       "工单记录" not in ticket_page))
        checks.append(("UI-5 转人工确实落单",
                       agent.load_tickets() != []))
    finally:
        # Windows 上必须先关 SQLite 连接，再删临时目录，否则文件被占用
        if conn is not None:
            conn.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        agent.chat = original_chat
        agent.SAVER = original_saver
        agent.PERSISTED_GRAPH = original_graph
        agent.TICKETS_FILE = original_tickets

    passed = sum(1 for _, ok in checks if ok)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"买家助手验收：{passed}/{len(checks)}")
    return passed == len(checks)


def democheck():
    """离线演示模式验收：六个场景按钮均驱动真实状态图，不调用 API。

    验证学姐意见里「自主规划 / 多工具协同 / 状态管理 / 异常恢复」在演示模式下可见。
    """
    checks = []
    original_chat = agent.chat
    original_tickets = agent.TICKETS_FILE
    tmp_dir = tempfile.mkdtemp()
    agent.TICKETS_FILE = Path(tmp_dir) / "tickets.json"

    try:
        at = run(AppTest.from_file(APP_PATH))
        checks.append(("DEMO-1 默认离线演示模式",
                       str(at.radio[0].value).startswith("离线")))

        # 多工具协同：一轮两个 tool_calls，节点轨迹两次 tool_exec / result_verify
        btn = find_button(at, "① 自主规划 + 多工具协同")
        checks.append(("DEMO-2 存在多工具协同场景按钮", btn is not None))
        if btn is not None:
            btn.click().run(timeout=RUN_TIMEOUT)
            page = all_text(at)
            nodes = (at.session_state["last_trace"] or {}).get("nodes") or []
            checks.append(("DEMO-2 一轮调用两个工具",
                           len(at.session_state["last_calls"]) == 2))
            checks.append(("DEMO-2 节点轨迹含两次执行与校验",
                           nodes.count("tool_exec") == 2
                           and nodes.count("result_verify") == 2))
            checks.append(("DEMO-2 答复含订单与物流事实",
                           "顺丰" in page and "已发货" in page))

        # 异常恢复：recover 节点 + 统一拒绝口径
        at2 = run(AppTest.from_file(APP_PATH))
        btn2 = find_button(at2, "② 异常恢复 + 统一拒绝")
        if btn2 is not None:
            btn2.click().run(timeout=RUN_TIMEOUT)
            nodes2 = (at2.session_state["last_trace"] or {}).get("nodes") or []
            page2 = all_text(at2)
            checks.append(("DEMO-3 异常恢复走 recover 节点", "recover" in nodes2))
            checks.append(("DEMO-3 统一拒绝且不泄露订单",
                           "不正确" in page2 and "核对" in page2
                           and "已签收" not in page2))

        # 催单安抚：S-1 程序补安抚，且事实保留
        at3 = run(AppTest.from_file(APP_PATH))
        btn3 = find_button(at3, "③ 催单安抚（S-1）")
        if btn3 is not None:
            btn3.click().run(timeout=RUN_TIMEOUT)
            page3 = all_text(at3)
            checks.append(("DEMO-4 催单场景补安抚",
                           "真的很抱歉让您久等了" in page3))
            checks.append(("DEMO-4 安抚不丢事实", "顺丰" in page3))

        # 转人工：后台落单，工单号进对话
        at4 = run(AppTest.from_file(APP_PATH))
        btn4 = find_button(at4, "④ 转人工落单")
        if btn4 is not None:
            btn4.click().run(timeout=RUN_TIMEOUT)
            page4 = all_text(at4)
            checks.append(("DEMO-5 转人工出工单号",
                           bool(re.search(r"T\d{6,}", page4))))

        # 缺参追问：不调用工具
        at5 = run(AppTest.from_file(APP_PATH))
        btn5 = find_button(at5, "⑤ 缺参追问")
        if btn5 is not None:
            btn5.click().run(timeout=RUN_TIMEOUT)
            page5 = all_text(at5)
            checks.append(("DEMO-6 缺参场景不调工具",
                           len(at5.session_state["last_calls"]) == 0))
            checks.append(("DEMO-6 缺参场景追问后四位",
                           "手机号后四位" in page5))

        # 多轮连续点击（回归）：第 2 轮不得复用上一轮的工具结果。
        # 历史缺陷：DemoChat 用全部历史 tool 消息判断阶段，点完异常恢复再点
        # 催单安抚时，第 2 轮不调工具、直接复述上一轮的统一拒绝话术。
        at6 = run(AppTest.from_file(APP_PATH))
        btn_a = find_button(at6, "② 异常恢复 + 统一拒绝")
        if btn_a is not None:
            btn_a.click().run(timeout=RUN_TIMEOUT)
            btn_b = find_button(at6, "③ 催单安抚（S-1）")
            if btn_b is not None:
                btn_b.click().run(timeout=RUN_TIMEOUT)
                nodes6 = (at6.session_state["last_trace"] or {}).get("nodes") or []
                chat6 = at6.session_state["chat"] or []
                last_answer = next(
                    (m["content"] for m in reversed(chat6)
                     if m.get("role") == "assistant"), "")
                checks.append(("DEMO-7 第 2 轮仍真实调用工具",
                               len(at6.session_state["last_calls"]) >= 1
                               and "tool_exec" in nodes6))
                checks.append(("DEMO-7 第 2 轮补安抚且保留事实",
                               "真的很抱歉让您久等了" in last_answer
                               and "顺丰" in last_answer))
                checks.append(("DEMO-7 不复述上一轮拒绝话术",
                               bool(last_answer) and "不正确" not in last_answer))
                evidence = " ".join(str(getattr(e, "value", "")) for e in at6.json)
                checks.append(("DEMO-7 证据面板不含上一轮失败返回",
                               '"ok": false' not in evidence))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        agent.chat = original_chat
        agent.TICKETS_FILE = original_tickets

    passed = sum(1 for _, ok in checks if ok)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"离线演示验收：{passed}/{len(checks)}")
    return passed == len(checks) and len(checks) >= 11


if __name__ == "__main__":
    ok1 = uicheck()
    ok2 = democheck()
    sys.exit(0 if (ok1 and ok2) else 1)
