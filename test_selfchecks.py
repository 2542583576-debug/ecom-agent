"""CI 回归入口：把 eval.py / ui_test.py 的既有自检固化为 pytest 用例。

全部用例使用假模型或合成轨迹，不调用真实 API、不产生费用。
早期 test_api.py 是手动连通性脚本（导入阶段直调百炼），
已由 pytest.ini 排除，CI 不会执行它。
"""

import importlib

_eval = importlib.import_module("eval")
_ui = importlib.import_module("ui_test")


def test_assertion_rules():
    """断言器自检：R1~R6 规则本身正确。"""
    assert _eval.selftest(), "断言器自检未全通过"


def test_state_graph_paths():
    """六节点状态图路径断言。"""
    assert _eval.graphcheck(), "状态图路径自检未全通过"


def test_checkpoint_resume():
    """SQLite checkpoint + 中断续跑 + 跨进程恢复。"""
    assert _eval.checkpointcheck(), "checkpoint 自检未全通过"


def test_identity_binding():
    """订单号 + 尾号双因子，六类样例 × 两工具。"""
    assert _eval.identitycheck(), "身份绑定自检未全通过"


def test_ticket_aggregation():
    """一轮多工具失败只落一张工单。"""
    assert _eval.ticketcheck(), "工单聚合自检未通过"


def test_soothe_narrowing():
    """S-1 安抚收窄 + R-5 掩盖失败防御 + 两条端到端回归。"""
    assert _eval.soothecheck(), "安抚收窄自检未全通过"


def test_combo_regression():
    """组合回归：一轮部分失败只落一单 + 多轮对话不串单。"""
    assert all(_eval.run_combo_e2e()), "组合回归未全通过"


def test_sqlite_and_api():
    """P1 数据层：10 并发建单唯一 + FastAPI 三接口冒烟。"""
    assert _eval.dbcheck(), "SQLite/FastAPI 自检未全通过"


def test_security():
    """P1 安全层：验证码生命周期 + 限速 + 强制开关。"""
    assert _eval.securitycheck(), "安全自检未全通过"


def test_observability():
    """P1 可观测层：脱敏 + P50/P95 + 日志结构 + 写失败降级。"""
    assert _eval.obscheck(), "可观测自检未全通过"


def test_buyer_ui():
    """买家界面端到端 20 项。"""
    assert _ui.uicheck(), "买家助手界面验收未全通过"


def test_offline_demo_ui():
    """离线演示界面 12 项。"""
    assert _ui.democheck(), "离线演示验收未全通过"


def test_rag_structure():
    """RAG 标注集结构 + 库外拒答（CI 降级环境也通过）。"""
    import rag_eval
    assert rag_eval.ragcheck(), "RAG 结构化验未通过"


def test_rag_cache_invalidation():
    """向量缓存失效：指纹一致复用 + 换模型/旧格式/维度不符重算。"""
    import rag_eval
    assert all(rag_eval.cachecheck()), "RAG 缓存失效自检未全通过"

