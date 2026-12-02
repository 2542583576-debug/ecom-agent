"""政策检索统一入口：关键词 + 字符向量混合召回，带拒答阈值和可注入 embedding。"""
import math, re
from collections import Counter

_EMBED = None  # 外部 embedding 注入点；None 时用本地字符向量，保证离线可用


def set_embedder(fn):
    """fn(text) -> list[float]。接百炼 embedding-v3 时调用它；传 None 回到本地。"""
    global _EMBED
    _EMBED = fn


def _local_vec(text):
    """字符 bigram 计数向量：中文无需分词库，零依赖。"""
    s = re.sub(r"\s+", "", str(text))
    grams = [s[i:i + 2] for i in range(len(s) - 1)] or [s]
    return Counter(grams)


_POLICY_VECS = {}   # 预计算政策向量：text -> vector


def set_policy_vectors(vecs):
    global _POLICY_VECS
    _POLICY_VECS = vecs


def _vec(text):
    if _EMBED is None:              # 降级时强制 bigram，不读预计算的 list 向量
        return _local_vec(text)
    if text in _POLICY_VECS:
        return _POLICY_VECS[text]
    return _EMBED(text)



def _sim(a, b):
    if _EMBED:
        dot = sum(x * y for x, y in zip(a, b))
        na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(y*y for y in b))
    else:
        common = set(a) & set(b)
        dot = sum(a[k] * b[k] for k in common)
        na = math.sqrt(sum(v*v for v in a.values()))
        nb = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def retrieve(query, policies, top_k=3, kw_weight=0.05, vec_weight=0.95, threshold=0.67):
    """混合检索：关键词命中数 + 字符向量余弦相似度，低于阈值视为未命中。"""
    # 政策库明确不覆盖的话题词：命中即拒答，先于向量检索。
    # 这是规则兜底，不是语义理解——新问法需人工补词。
    OUT_OF_SCOPE = (
        "过期",  "差旅", "到账", "退款", "实体店",
        "保质期", "清洗", "保养", "指定", "积分", "会员",
        "分期", "货到付款", "微信支付", "实体店", "合并付款", "公司",
    )
    if any(w in str(query) for w in OUT_OF_SCOPE):
        return []
    q_vec = _vec(query)
    hits = []
    for p in policies:
        kw = sum(1 for k in p["kw"] if k in query)
        sim = _sim(q_vec, _vec(p["title"] + p["text"] + " " + " ".join(p["kw"])))
        score = kw_weight * kw + vec_weight * sim
        if kw or sim >= threshold:
            hits.append({**p, "score": round(score, 3), "sim": round(sim, 3)})
    hits.sort(key=lambda h: -h["score"])
    return hits
