"""安全层：短信验证码生命周期 + 滑动窗口限速。

不侵入 Agent 状态图，默认不强制——现有 16 条评测与 12 条身份用例仍走
「订单号 + 手机号后四位」直连口径；开启 REQUIRE_SMS=1 后才在 API 入口强制。

设计要点：
- 验证码 6 位数字，TTL 5 分钟，单次签发最多尝试 5 次，成功后一次性消费；
- dev 模式（SMS_DEV_MODE=1，默认）在签发响应中回显 dev_code，供演示与自检；
  生产模式置 0，响应不含验证码，需接真实短信网关（预留 send_sms 钩子）；
- 限速用滑动窗口，按 key 计数，窗口过了自动恢复；同一 key 的失败尝试单独计数。
- 全部内存态、进程内，单实例部署适用；多实例需换成 Redis（见 PRD 局限）。
"""
import config
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque

CODE_TTL = int(os.getenv("SMS_CODE_TTL", "300"))          # 5 分钟
MAX_ATTEMPTS = int(os.getenv("SMS_MAX_ATTEMPTS", "5"))
DEV_MODE = os.getenv("SMS_DEV_MODE", "1") in ("1", "true", "True")

_SEND_MIN_INTERVAL = 60      # 同一订单+尾号 60 秒内只能发一次
_SEND_IP_LIMIT = 10          # 同一 IP 60 秒内最多 10 次发码
_SEND_IP_WINDOW = 60
_CHAT_IP_LIMIT = 30          # 同一 IP 60 秒内最多 30 次对话
_CHAT_IP_WINDOW = 60

_lock = threading.Lock()
_codes = {}                  # token -> 验证码记录
_failed_attempts = defaultdict(int)
_hits = defaultdict(deque)   # key -> 时间戳队列
_last_sent = {}              # (order_id, phone_tail) -> 时间戳


def _now():
    """可注入时钟，自检里替换它即可验证 TTL 过期与窗口恢复，无需真实等待。"""
    return time.time()


class RateLimited(Exception):
    def __init__(self, key, retry_after):
        super().__init__(f"请求过于频繁：{key}，请 {retry_after:.0f} 秒后重试")
        self.key = key
        self.retry_after = retry_after


def reset():
    """清空全部内存态，供自检隔离使用。"""
    with _lock:
        _codes.clear()
        _failed_attempts.clear()
        _hits.clear()
        _last_sent.clear()


def _prune(q, now, window):
    while q and q[0] <= now - window:
        q.popleft()


def check_rate(key, limit, window, now=None):
    """滑动窗口限速：通过则记录一次命中，超限抛 RateLimited。"""
    now = _now() if now is None else now
    with _lock:
        q = _hits[key]
        _prune(q, now, window)
        if len(q) >= limit:
            raise RateLimited(key, max(0.0, q[0] + window - now))
        q.append(now)


def send_sms(phone_tail, code):
    """生产短信网关钩子：默认只打印，不真发。接入厂商 SDK 时替换本函数。"""
    if not DEV_MODE:
        print(f"[SMS] 尾号 {phone_tail} 验证码已生成（未接入真实短信网关）")


def issue_code(order_id, phone_tail, ip="local"):
    """签发验证码。返回 (响应 dict, 错误 str)；错误为 None 表示成功。

    token 是后续 confirm 的凭证；dev_code 只在 dev 模式返回。
    """
    oid = str(order_id or "").strip()
    tail = str(phone_tail or "").strip()
    if not re.fullmatch(r"\d{4}", tail):
        return None, "手机号后四位格式不正确"

    now = _now()
    check_rate(f"ip:{ip}:send", _SEND_IP_LIMIT, _SEND_IP_WINDOW, now)
    with _lock:
        last = _last_sent.get((oid, tail))
        if last is not None and now - last < _SEND_MIN_INTERVAL:
            raise RateLimited(f"send:{oid}:{tail}", _SEND_MIN_INTERVAL - (now - last))
        _last_sent[(oid, tail)] = now

    code = f"{secrets.randbelow(1000000):06d}"
    token = secrets.token_urlsafe(24)
    with _lock:
        _codes[token] = {
            "code": code, "order_id": oid, "phone_tail": tail,
            "issued_at": now, "attempts": 0, "verified": False,
        }
        _failed_attempts.pop(token, None)
    send_sms(tail, code)

    resp = {
        "ok": True, "token": token, "expires_in": CODE_TTL,
        "message": f"验证码已发送至尾号 {tail} 的手机号（演示环境，非真实短信）",
    }
    if DEV_MODE:
        resp["dev_code"] = code
    return resp, None


def confirm_code(token, code):
    """校验验证码。成功返回一次性 verify_token；失败返回剩余次数。"""
    with _lock:
        rec = _codes.get(token)
        if rec is None:
            return None, "验证码不存在或已失效"
        if _now() - rec["issued_at"] > CODE_TTL:
            _codes.pop(token, None)
            return None, "验证码已过期"
        if rec["verified"]:
            return None, "该验证码已使用"
        if rec["attempts"] >= MAX_ATTEMPTS:
            _codes.pop(token, None)
            return None, "尝试次数过多，请重新获取验证码"
        if str(code or "").strip() != rec["code"]:
            rec["attempts"] += 1
            left = MAX_ATTEMPTS - rec["attempts"]
            if left <= 0:
                _codes.pop(token, None)
                return None, "尝试次数过多，请重新获取验证码"
            return None, f"验证码错误，还可尝试 {left} 次"

        # 成功即消费原 token，换发一次性 verify_token
        rec["verified"] = True
        verify_token = secrets.token_urlsafe(24)
        _codes.pop(token, None)
        _codes[verify_token] = {
            "order_id": rec["order_id"], "phone_tail": rec["phone_tail"],
            "issued_at": _now(), "verified": True, "attempts": 0, "code": None,
        }
        return {
            "ok": True, "verify_token": verify_token, "expires_in": CODE_TTL,
            "order_id": rec["order_id"],
        }, None


def consume_verify_token(verify_token, order_id):
    """API 强制模式下消费 verify_token，校验订单号匹配且未过期。"""
    with _lock:
        rec = _codes.get(verify_token)
        if rec is None or not rec.get("verified"):
            return False, "验证令牌无效，请先获取并校验短信验证码"
        if _now() - rec["issued_at"] > CODE_TTL:
            _codes.pop(verify_token, None)
            return False, "验证令牌已过期，请重新验证"
        if str(order_id or "").strip() != rec["order_id"]:
            return False, "验证令牌与本订单不匹配"
        _codes.pop(verify_token, None)
        return True, ""


def valid_verify_token(verify_token, order_id):
    """只校验不消费，供 /chat 在调用 handle 前把关。"""
    with _lock:
        rec = _codes.get(verify_token)
        if rec is None or not rec.get("verified"):
            return False
        if _now() - rec["issued_at"] > CODE_TTL:
            _codes.pop(verify_token, None)
            return False
        return str(order_id or "").strip() == rec["order_id"]
