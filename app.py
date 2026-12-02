"""买家智能助手：C 端对话形态 + 双视角证据层。

- 主界面只有对话气泡与输入框，不出现坐席工作台概念
- 演示视角（默认）额外展示节点轨迹与工具详情，作为工程能力证据；买家视角隐藏
- 证据面板对手机号后四位与用户 ID 做掩码，不在界面泄露凭证
- 确认关卡不在界面暴露（底层节点保留作 checkpoint 工程证据）；转人工后台落单，工单号出现在对话里
"""

import html
import json
import time
import uuid

import streamlit as st

import agent as agent_module
from agent import RunTrace, handle, new_messages, transcribe
from demo_chat import DemoChat

_REAL_CHAT = agent_module.chat  # 真实模型调用，切回「真实模式」时恢复

st.set_page_config(page_title="智能购物助手", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
.block-container{max-width:1200px;padding:12px 24px 24px 24px;}
div[data-testid="stAppViewContainer"]{background:#f5f7fb;}
[data-testid="stHeader"]{background:#f5f7fb;}
.assist-head{background:#fff;border:1px solid #e7ebf2;border-left:4px solid #4f7cff;
  border-radius:14px;padding:14px 22px;margin-bottom:12px;box-shadow:0 2px 8px rgba(0,0,0,.03);}
.assist-head h1{font-size:18px;margin:0;color:#2b2b2b;letter-spacing:.3px;}
.assist-head span{font-size:12px;color:#8892a4;margin-left:10px;}
div[data-testid="stChatMessage"]{border-radius:12px;padding:10px 14px;margin:7px 0;
  border:1px solid #e7ebf2;background:#fff;}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background:#eef4ff;border-color:#d7e3fb;}
.bubble-ts{font-size:11px;color:#9aa3b2;margin-top:3px;}
.node-chip{display:inline-block;padding:3px 9px;margin:2px 3px;border-radius:12px;
  background:#e8eefc;border:1px solid #cfdbf7;color:#34509a;font-size:11px;font-weight:600;}
.node-chip.recover{background:#fff0e8;border-color:#ffd0b0;color:#b35a20;}
.node-chip.respond{background:#e7f6ee;border-color:#bfe6cf;color:#20794a;}
.trace-box{background:#fff;border:1px solid #e7ebf2;border-radius:10px;padding:10px 12px;}
.quick-note{font-size:11px;color:#9aa3b2;margin-top:8px;}
.stButton>button{border-radius:9px;}
</style>
""", unsafe_allow_html=True)

# ---------- 会话状态 ----------
DEFAULTS = {
    "session_id": None, "messages": None, "last_calls": [], "last_trace": None,
    "pending_reply": None, "chat": [], "view_mode": "演示视角",
    "show_audio": False,
    "run_mode": "离线演示（不调 API）",
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
if st.session_state.messages is None:
    st.session_state.messages = new_messages()

SENSITIVE_KEYS = {"phone_tail", "user_id"}


def mask_payload(value):
    """证据面板脱敏：凭证字段只显示掩码，原始值留在底层 trace。"""
    if isinstance(value, dict):
        return {
            k: ("****" if k in SENSITIVE_KEYS else mask_payload(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [mask_payload(v) for v in value]
    return value


def tool_results():
    """只取本轮工具原始返回：最后一条 user 消息之后、上限 6 条。

    证据面板必须与当前这轮答复对应；若取全部历史，上一轮的返回会混进来，
    看起来像「本轮明明没调工具却有原始返回」。
    """
    messages = st.session_state.messages or []
    last_user = -1
    for i, message in enumerate(messages):
        if message.get("role") == "user":
            last_user = i
    results = []
    for message in messages[last_user + 1:]:
        if message.get("role") != "tool":
            continue
        try:
            results.append(json.loads(message.get("content") or "{}"))
        except Exception:
            results.append({"raw": message.get("content")})
        if len(results) >= 6:
            break
    return results


def submit(question):
    """快捷场景按钮：把问题挂起，下一轮由 run_turn 统一执行。"""
    st.session_state.pending_reply = question


def append_message(role, content):
    st.session_state.chat.append({
        "role": role, "content": content,
        "ts": time.strftime("%H:%M:%S"), "epoch": time.time(),
    })


def render_bubble(role, content, ts=""):
    with st.chat_message(role):
        body = html.escape(str(content)).replace("\n", "<br>")
        st.markdown(body, unsafe_allow_html=True)
        if ts:
            st.markdown(
                f'<div class="bubble-ts">{html.escape(ts)}</div>',
                unsafe_allow_html=True,
            )


def run_turn(question):
    """同一轮内完成：用户消息上屏 → 查询中占位 → 执行 → 回答上屏。

    不再用「先 append 再 rerun」的两段式，避免用户提交后页面空一跳。
    """
    append_message("user", question)
    render_bubble("user", question, st.session_state.chat[-1]["ts"])

    offline = st.session_state.run_mode.startswith("离线")
    agent_module.chat = DemoChat() if offline else _REAL_CHAT

    if st.session_state.session_id is None:
        st.session_state.session_id = f"buyer-{uuid.uuid4().hex[:8]}"

    trace = RunTrace(question)
    holder = st.empty()
    with holder.container():
        with st.chat_message("assistant"):
            st.markdown("正在查询…")
    try:
        with st.spinner("正在查询…"):
            # 演示模式不传 session_id：不写 checkpoints，也不依赖真实模型的历史上下文
            if offline:
                answer, msgs, calls = handle(
                    question, st.session_state.messages, trace=trace)
            else:
                answer, msgs, calls = handle(
                    question, st.session_state.messages, trace=trace,
                    session_id=st.session_state.session_id,
                )
    finally:
        holder.empty()

    st.session_state.messages = msgs
    st.session_state.last_calls = calls
    st.session_state.last_trace = trace.as_dict()
    append_message("assistant", answer)
    st.rerun()


# ---------- 顶部 ----------
head_left, head_right = st.columns([5, 1])
with head_left:
    st.markdown("""
<div class="assist-head">
  <h1>🛍️ 智能购物助手 · 订单与物流</h1>
  <span>输入订单号与手机号后四位，回车即可查询</span>
</div>
""", unsafe_allow_html=True)
with head_right:
    if st.button("新对话", use_container_width=True):
        st.session_state.session_id = None
        st.session_state.messages = new_messages()
        st.session_state.last_calls = []
        st.session_state.last_trace = None
        st.session_state.chat = []
        st.session_state.pending_reply = None
        st.rerun()

run_mode = st.radio(
    "运行模式", ["离线演示（不调 API）", "真实模型（需百炼余额）"],
    horizontal=True, key="run_mode",
)
if run_mode.startswith("离线"):
    st.caption("演示模式用假模型驱动真实状态图，不消耗 API；任务规划、工具协同、异常恢复均真实运行。")
else:
    st.caption("真实模式会调用百炼 API；账户欠费时会返回 [API错误 400]，请改用离线演示。")

view_mode = st.radio(
    "视角", ["买家视角", "演示视角"], horizontal=True,
    key="view_mode", label_visibility="collapsed",
)

# 买家视角用单列占满宽度；演示视角才分出证据列
if view_mode == "演示视角":
    chat_col, evidence_col = st.columns([2, 1], gap="medium")
else:
    chat_col = st.container()
    evidence_col = None

# =========================================================
# 主区：对话气泡 + 输入框 + 快捷提问
# =========================================================
with chat_col:
    # ---------- 对话气泡（历史）----------
    for item in st.session_state.chat:
        render_bubble(
            "user" if item.get("role") == "user" else "assistant",
            item.get("content", ""), item.get("ts", ""),
        )
    if not st.session_state.chat:
        st.caption("输入订单号与手机号后四位即可查询。")

    # ---------- Agent 能力场景按钮 ----------
    scenes = [
        ("① 自主规划 + 多工具协同", "我的订单1001尾号8823到哪了？运费多少？"),
        ("② 异常恢复 + 统一拒绝", "查订单1002尾号0000的状态"),
        ("③ 催单安抚（S-1）", "订单1001尾号8823都三天了还没发货"),
        ("④ 转人工落单", "我要投诉，赔偿我的损失"),
        ("⑤ 缺参追问", "我想查一下订单1001的物流"),
        ("⑥ 查物流", "查物流1002尾号4410"),
    ]
    scene_cols = st.columns(3)
    for i, (label, question) in enumerate(scenes):
        if scene_cols[i % 3].button(label, use_container_width=True, key=f"scene-{i}"):
            submit(question)
            st.rerun()
    if view_mode == "演示视角":
        st.markdown(
            '<div class="quick-note">点击场景后看右侧「节点轨迹 / 工具调用详情」——'
            '这是 Agent 与聊天机器人的区别。以上为合成数据，非真实订单</div>',
            unsafe_allow_html=True)
    else:
        st.markdown('<div class="quick-note">以上为合成数据，非真实订单</div>',
                    unsafe_allow_html=True)

    # ---------- 语音输入 ----------
    if st.session_state.show_audio:
        with st.container(border=True):
            audio = st.audio_input("录音转文字", key="voice")
            if audio is not None:
                with st.spinner("正在识别语音…"):
                    text = transcribe(audio.getvalue(), audio.type or "audio/wav")
                if text and not text.startswith("["):
                    st.session_state.show_audio = False
                    st.session_state.pending_reply = text
                    st.rerun()
                else:
                    st.warning(text)
    else:
        if st.button("🎤 语音输入", use_container_width=True):
            st.session_state.show_audio = True
            st.rerun()

    # ---------- 输入框：回车发送，固定在列底部 ----------
    typed = st.chat_input("输入订单号与手机号后四位，例如：订单1001尾号8823到哪了？")
    active = st.session_state.pending_reply or typed
    if active:
        st.session_state.pending_reply = None
        run_turn(str(active).strip())

# =========================================================
# 证据区：仅演示视角渲染，默认可见且凭证脱敏
# =========================================================
if view_mode == "演示视角" and evidence_col is not None:
    with evidence_col:
        st.subheader("节点轨迹")
        st.caption("intent_check 识别 → plan 规划 → tool_exec 执行 → result_verify 校验 → recover 恢复 → respond 回复")
        nodes = (st.session_state.last_trace or {}).get("nodes") or []
        if nodes:
            chips = "".join(
                f'<span class="node-chip {node}">{node}</span>' for node in nodes
            )
            st.markdown(f'<div class="trace-box">{chips}</div>',
                        unsafe_allow_html=True)
        else:
            st.caption("本轮暂无轨迹")

        st.subheader("工具调用详情")
        if st.session_state.last_calls:
            st.caption("入参（凭证已掩码）")
            for call in st.session_state.last_calls:
                st.json(mask_payload(call))
            st.caption("原始返回（凭证已掩码）")
            for result in tool_results():
                st.json(mask_payload(result))
        else:
            st.caption("本轮未调用工具")
