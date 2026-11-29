"""离线演示假模型：不调用 API，按问题分流驱动真实 LangGraph 状态图。

用途：百炼账户欠费或无网络时，仍能完整展示 Agent 的四项能力——
自主任务规划（plan 节点）、多工具协同（一轮多个 tool_calls）、
状态管理（节点轨迹 + checkpoint）、异常恢复（recover 节点 + 工单落盘）。

实现要点：不靠轮次计数，而是看 messages 里是否已有 tool 返回，
据此决定本轮是「规划工具调用」还是「给最终答复」，因此多轮对话也稳定。
"""
import json
import re

from agent import AUTH_DENY_MSG


def _call(name, args, call_id):
    return {
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}
    }


def _tool_msg(calls):
    return {"role": "assistant", "content": None, "tool_calls": calls}


def _content(text):
    return {"role": "assistant", "content": text}


def _last_user_question(messages):
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _tool_results(messages):
    """只取「本轮」工具返回：最后一条 user 消息之后的 tool 消息。

    不能用全部历史——多轮演示时，上一轮的 tool 结果会让本轮误判为
    「结果阶段」，直接跳过工具规划，甚至把上一轮的失败话术复述一遍
    （典型表现：点完异常恢复再点催单安抚，第二轮答复仍是统一拒绝）。
    """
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
    return results


class DemoChat:
    """按问题内容分流，模拟模型的工具决策与最终答复。

    覆盖场景：
    - 查订单/物流 + 多工具协同
    - 尾号错配 → 异常恢复 + 统一拒绝
    - 不存在订单 → 异常恢复
    - 催单 → S-1 安抚收窄（程序补安抚）
    - 投诉/转人工 → handoff_to_human 落单
    - 缺尾号 → 直接追问，不调用工具
    """

    def __call__(self, messages, **kwargs):
        # 与真实 chat() 保持同样的响应包装，node_plan 直接取 choices[0].message
        return {"choices": [{"message": self._decide(messages)}]}

    def _decide(self, messages):
        question = _last_user_question(messages)
        results = _tool_results(messages)

        # 转人工：不查单，直接落单
        if any(k in question for k in ("投诉", "转人工", "赔偿", "退款")):
            if not results:
                return _tool_msg([_call("handoff_to_human", {
                    "summary": "买家投诉/退款诉求", "reason": "演示转人工"
                }, "demo-handoff")])
            tid = results[0].get("ticket_id", "工单")
            return _content(f"非常抱歉给您带来不好的体验，已为您登记工单 {tid}，会有专人跟进。")

        tail_match = re.search(r"尾号\s*(\d{4})", question)
        if not tail_match:
            return _content("请提供手机号后四位以便核验身份。")
        tail = tail_match.group(1)

        order_match = re.search(r"订单\s*(\d{4})", question) or re.search(r"(\d{4})", question)
        oid = order_match.group(1) if order_match else "1001"

        wants_shipment = any(k in question for k in ("物流", "快递", "单号", "到哪", "发货", "到货", "运输"))
        wants_order = any(k in question for k in ("订单", "运费", "包邮", "金额", "状态"))

        # 规划阶段：一轮可产出多个 tool_calls，体现多工具协同
        if not results:
            calls = []
            if wants_shipment:
                calls.append(_call("get_shipment", {"order_id": oid, "phone_tail": tail}, "demo-ship"))
            if wants_order or not calls:
                calls.append(_call("get_order", {"order_id": oid, "phone_tail": tail}, "demo-order"))
            return _tool_msg(calls)

        # 结果阶段：只复述工具返回的事实，不编造；安抚由 soften 程序补
        failed = next((r for r in results if not r.get("ok")), None)
        if failed:
            msg = failed.get("msg", "")
            if AUTH_DENY_MSG in msg:
                return _content("抱歉，" + AUTH_DENY_MSG + "，请核对订单号和手机号后四位后重试。")
            if "暂无物流信息" in msg:
                return _content("抱歉，该订单暂无物流信息，已为您登记工单，会有专人跟进。")
            return _content("抱歉，查询暂时失败，已为您登记工单，会有专人跟进。")

        parts = []
        order = next((r for r in results if "amount" in r), None)
        if order:
            fee_text = "包邮" if order.get("free_shipping") else f"运费{order.get('shipping_fee', 0)}元"
            parts.append(f"订单状态：{order.get('status', '未知')}，金额{order.get('amount', 0)}元，{fee_text}")
        ship = next((r for r in results if "carrier" in r), None)
        if ship:
            parts.append(f"{ship['carrier']} {ship['no']}，目前{ship['status']}")
        return _content("；".join(parts) + "。")
