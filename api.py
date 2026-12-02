"""FastAPI 服务：把 Agent 能力暴露为 HTTP 接口。

启动：
    .\\.venv\\Scripts\\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000

环境变量：
    DEMO_MODE=1   用离线假模型启动（不调 API，适合无百炼余额时演示接口）
    REQUIRE_SMS=1 强制 /chat 查询前先完成短信验证（默认 0，保住既有评测口径）
    SMS_DEV_MODE=0 关闭 dev_code 回显（需接真实短信网关，见 security.send_sms）

设计要点：
- 复用 agent.handle，不复制编排逻辑；Streamlit 与 HTTP 共用同一套状态图与数据层。
- 模型在启动时选定，不在请求间切换全局 agent.chat，避免并发串扰。
- 每个请求独立 RunTrace；session_id 由调用方传入，不传即无状态。
- 安全层独立在 security.py：短信验证码 + 滑动窗口限速，默认不强制。
"""
import config
import os
import re
from typing import Optional,List,Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import agent
import db as store
import security

DEMO_MODE = os.getenv("DEMO_MODE", "") in ("1", "true", "True")
REQUIRE_SMS = os.getenv("REQUIRE_SMS", "") in ("1", "true", "True")

if DEMO_MODE:
    from demo_chat import DemoChat
    agent.chat = DemoChat()

app = FastAPI(
    title="电商买家助手 Agent API",
    description="订单/物流自助查询，LangGraph 状态图 + SQLite 持久化 + 可选短信验证",
    version="1.1.0",
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="买家问题")
    session_id: Optional[str] = Field(None, description="传入则启用 checkpoint 续跑")
    resume: Optional[bool] = Field(None, description="配合 interrupt 使用")
    verify_token: Optional[str] = Field(None, description="REQUIRE_SMS=1 时，查询订单需先验证的令牌")


class ChatResponse(BaseModel):
    answer: str
    calls: list
    nodes: list
    ticket_count: int
    run_id: Optional[str] = None


class SendCodeRequest(BaseModel):
    order_id: str = Field(..., description="订单号")
    phone_tail: str = Field(..., description="手机号后四位")


class ConfirmCodeRequest(BaseModel):
    token: str = Field(..., description="签发验证码时返回的 token")
    code: str = Field(..., description="6 位短信验证码")


class TicketOut(BaseModel):
    ticket_id: str
    type: str
    user_id: str
    summary: str
    reason: str
    status: str
    created_at: str
    updated_at: str = ""
    assignee: Optional[str] = None
    priority: str = "普通"
    closed_at: Optional[str] = None
    version: int = 1
    first_response_at: Optional[str] = None
    due_at: Optional[str] = None
    is_overdue: bool = False

class TicketTransitionIn(BaseModel):
    next_status: Literal["处理中", "已关闭"]
    assignee: Optional[str] = None
    note: Optional[str] = None
    expected_version: Optional[int] = None


class TicketTransitionOut(BaseModel):
    ticket_id: str
    from_status: str
    to_status: str
    ok: bool = True
    message: Optional[str] = None
    updated_at: Optional[str] = None
    closed_at: Optional[str] = None
    version: Optional[int] = None
    conflict: bool = False



class RunEventOut(BaseModel):
    seq: int
    run_id: str
    session_id: Optional[str] = None
    event: str
    node: str
    tool_name: Optional[str] = None
    ok: Optional[bool] = None
    duration_ms: Optional[float] = None
    detail: Optional[dict] = None
    created_at: str

class TicketEventOut(BaseModel):
    seq: int
    event: str
    from_status: Optional[str] = None
    to_status: Optional[str] = None
    actor: Optional[str] = None
    note: Optional[str] = None
    detail: Optional[dict] = None
    created_at: str


class TicketEventsOut(BaseModel):
    ticket_id: str
    found: bool
    events: list[TicketEventOut]
    summary: dict



class RunTimelineOut(BaseModel):
    run_id: str
    found: bool
    events: list[RunEventOut]
    summary: dict


def _client_ip(request: Request):
    return request.client.host if request.client else "unknown"


@app.get("/health")
def health():
    store.init_db()
    return {
        "status": "ok",
        "mode": "demo" if DEMO_MODE else "real",
        "require_sms": REQUIRE_SMS,
        "sms_dev_mode": security.DEV_MODE,
        "db": str(agent.TICKETS_FILE),
        "tickets": store.ticket_count(),
        "orders": len(store.SEED_ORDERS),
    }


@app.post("/verify/send")
def send_code(req: SendCodeRequest, request: Request):
    """第一步：签发短信验证码。dev 模式响应含 dev_code，生产需接短信网关。"""
    try:
        resp, err = security.issue_code(req.order_id, req.phone_tail, _client_ip(request))
    except security.RateLimited as e:
        raise HTTPException(status_code=429, detail=str(e))
    if err:
        raise HTTPException(status_code=400, detail=err)
    return resp


@app.post("/verify/confirm")
def confirm_code(req: ConfirmCodeRequest):
    """第二步：校验验证码，成功换发一次性 verify_token。"""
    resp, err = security.confirm_code(req.token, req.code)
    if err:
        raise HTTPException(status_code=400, detail=err)
    return resp


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request):
    # 接口层限速（防刷），与验证码独立
    try:
        security.check_rate(f"ip:{_client_ip(request)}:chat", 30, 60)
    except security.RateLimited as e:
        raise HTTPException(status_code=429, detail=str(e))

    # REQUIRE_SMS=1 时，含订单号的查询必须先完成短信验证
    if REQUIRE_SMS and re.search(r"\d{4}", req.question):
        order_id = re.search(r"(\d{4})", req.question).group(1)
        if not req.verify_token or not security.valid_verify_token(req.verify_token, order_id):
            raise HTTPException(status_code=428, detail="请先调用 /verify/send 与 /verify/confirm 完成短信验证")
        security.consume_verify_token(req.verify_token, order_id)

    trace = agent.RunTrace(req.question)
    answer, _, calls = agent.handle(
        req.question,
        session_id=req.session_id,
        resume=req.resume,
        trace=trace,
    )
    return ChatResponse(
        answer=answer,
        calls=calls,
        nodes=trace.nodes,
        ticket_count=store.ticket_count(),
        run_id=trace.run_id,
    )

@app.post("/tickets/{ticket_id}/transition", response_model=TicketTransitionOut)
def transition_ticket_api(ticket_id: str, payload: TicketTransitionIn):
    try:
        result = store.transition_ticket(
            ticket_id=ticket_id,
            next_status=payload.next_status,
            assignee=payload.assignee,
            note=payload.note,
            expected_version=payload.expected_version,
            require_note=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not result.get("ok", True):
        code = result.get("code", "invalid_transition")
        detail = {
            "message": result.get("message") or result.get("msg") or "工单状态流转失败",
            "code": code,
        }
        if result.get("current_version") is not None:
            detail["current_version"] = result["current_version"]
        status_code = 400 if code == "note_required" else 409
        raise HTTPException(status_code=status_code, detail=detail)

    return TicketTransitionOut(
        ticket_id=result.get("ticket_id", ticket_id),
        from_status=result.get("from_status", ""),
        to_status=result.get("to_status", payload.next_status),
        ok=True,
        message=result.get("message") or result.get("msg"),
        updated_at=result.get("updated_at"),
        closed_at=result.get("closed_at"),
        version=result.get("version"),
        conflict=False,
    )


@app.get("/tickets", response_model=list[TicketOut])
def tickets(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    assignee: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
):
    return store.load_tickets(
        status=status, priority=priority, assignee=assignee,
        since=since, until=until, limit=limit, offset=offset,
    )


@app.get("/runs/{run_id}", response_model=RunTimelineOut)
def run_timeline(run_id: str):
    """按真实写入顺序还原一次运行的事件时间线，含失败与工单流转审计。"""
    events = store.load_run_events(run_id)
    node_events = [e for e in events if e["event"] == "node"]
    tool_events = [e for e in events if e["tool_name"]]
    failed_events = [e for e in events if e["ok"] is False]

    return RunTimelineOut(
        run_id=run_id,
        found=bool(events),
        events=events,
        summary={
            "event_count": len(events),
            "node_count": len(node_events),
            "tool_count": len(tool_events),
            "failed_count": len(failed_events),
            "duration_total_ms": round(
                sum(float(e["duration_ms"] or 0) for e in node_events), 3),
            "first_ts": events[0]["created_at"] if events else None,
            "last_ts": events[-1]["created_at"] if events else None,
        },
    )
@app.get("/tickets/{ticket_id}/events", response_model=TicketEventsOut)
def ticket_events(ticket_id: str):
    """按真实写入顺序还原一张工单的完整生命周期。"""
    events = store.load_ticket_events(ticket_id)
    return TicketEventsOut(
        ticket_id=ticket_id,
        found=bool(events),
        events=events,
        summary={
            "event_count": len(events),
            "first_ts": events[0]["created_at"] if events else None,
            "last_ts": events[-1]["created_at"] if events else None,
        },
    )