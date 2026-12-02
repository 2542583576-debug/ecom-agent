"""RAG 检索评测：三指标 + CI 结构化验。有 KEY 走真语义，无 KEY 降级 bigram。"""
import json
import random
import sys
from pathlib import Path
import agent, retriever

CASES = Path(__file__).parent / "rag_cases.jsonl"


def calibrate():
    """留出集校准：70% 调参、30% 验证。返回 (最佳阈值, 验证集统计)。"""
    cases = load_cases()
    random.Random(42).shuffle(cases)
    cut = int(len(cases) * 0.7)
    tune, val = cases[:cut], cases[cut:]

    best_t, best_score = None, -1
    # 在调参集上搜阈值：命中 + 拒答 同时最优
    for t in [x / 100 for x in range(50, 90)]:
        s, _ = evaluate(threshold=t, cases=tune)
        score = s["hit"] + s["abstain"]
        if score > best_score:
            best_t, best_score = t, score
    vs, _ = evaluate(threshold=best_t, cases=val)
    print("调参集最佳阈值 %.2f（调参得分 %d）" % (best_t, best_score))
    print("验证集：命中 %d/%d 拒答 %d/%d" % (
        vs["hit"], vs["internal"], vs["abstain"], vs["external"]))
    return best_t, vs


def load_cases():
    with open(CASES, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(top_k=3, threshold=None, cases=None):
    """返回 (stats, details)。threshold 覆盖 retriever 默认值；cases 用于留出集。"""
    cases = cases if cases is not None else load_cases()
    stats = {"total": len(cases), "internal": 0, "external": 0,
             "hit": 0, "exact": 0, "abstain": 0}
    details = []
    for c in cases:
        if threshold is None:
            ids = [h["id"] for h in retriever.retrieve(c["question"], agent.POLICIES, top_k=top_k)]
        else:
            ids = [h["id"] for h in retriever.retrieve(
                c["question"], agent.POLICIES, top_k=top_k, threshold=threshold)]
        if c["expect"] is None:
            stats["external"] += 1
            ok = not ids
            stats["abstain"] += int(ok)
        else:
            stats["internal"] += 1
            stats["hit"] += int(c["expect"] in ids)
            stats["exact"] += int(bool(ids) and ids[0] == c["expect"])
            ok = c["expect"] in ids
        details.append({"id": c["id"], "expect": c["expect"], "got": ids, "ok": ok})
    return stats, details


def ragcheck():
    """CI 用：标注集格式合法 + 库外拒答生效。不依赖 KEY，不用真实指标做硬断言。"""
    cases = load_cases()
    if not cases or any("question" not in c or "expect" not in c for c in cases):
        return False
    stats, _ = evaluate()
    return stats["external"] > 0 and stats["abstain"] == stats["external"]


def cachecheck():
    """缓存失效自检：假 embedding + 临时文件，不调 API、不碰真实缓存。

    四条路径：首次全量写入 / 指纹一致复用 / 换模型重算 / 旧格式无指纹重算 / 维度不符降级。
    """
    import shutil
    import tempfile

    results = []
    saved = {"KEY": agent.KEY, "MODEL": agent.EMBED_MODEL, "DIM": agent.EMBED_DIM,
             "FILE": agent.POLICY_VECS_FILE, "EMBED": agent._text_embedding,
             "EMBEDDER": retriever._EMBED}
    tmp = Path(tempfile.mkdtemp())
    try:
        agent.KEY = "fake-key-for-cachecheck"
        agent.EMBED_MODEL = "fake-embed-v1"
        agent.EMBED_DIM = 8
        agent.POLICY_VECS_FILE = tmp / "policy_vectors.json"
        calls = {"n": 0}

        def fake_embed(text):
            calls["n"] += 1
            return [0.1] * 8

        agent._text_embedding = fake_embed

        r1 = agent._init_policy_vectors()
        blob = json.loads(agent.POLICY_VECS_FILE.read_text(encoding="utf-8"))
        ok1 = (len(r1) == len(agent.POLICIES)
               and calls["n"] == len(agent.POLICIES)
               and bool(blob.get("_meta", {}).get("fingerprint")) and "vectors" in blob)
        results.append(ok1)
        print(("[PASS] " if ok1 else "[FAIL] ") + "缓存首次全量写入 + meta 指纹")

        calls["n"] = 0
        r2 = agent._init_policy_vectors()
        ok2 = calls["n"] == 0 and r2 == r1
        results.append(ok2)
        print(("[PASS] " if ok2 else "[FAIL] ") + "指纹一致直接复用（0 次调用）")

        agent.EMBED_MODEL = "fake-embed-v2"
        calls["n"] = 0
        r3 = agent._init_policy_vectors()
        ok3 = calls["n"] == len(agent.POLICIES) and r3 == r1
        results.append(ok3)
        print(("[PASS] " if ok3 else "[FAIL] ") + "换模型指纹变化整包重算")

        agent.POLICY_VECS_FILE.write_text(
            json.dumps({t: [0.9] * 8 for t in r1}, ensure_ascii=False), encoding="utf-8")
        calls["n"] = 0
        r4 = agent._init_policy_vectors()
        ok4 = calls["n"] == len(agent.POLICIES) and r4 == r1
        results.append(ok4)
        print(("[PASS] " if ok4 else "[FAIL] ") + "旧格式无指纹视为失效重算")

        agent._text_embedding = lambda text: [0.1] * 4
        agent.POLICY_VECS_FILE.write_text("{}", encoding="utf-8")
        r5 = agent._init_policy_vectors()
        ok5 = r5 == {}
        results.append(ok5)
        print(("[PASS] " if ok5 else "[FAIL] ") + "维度不符降级回空（走 bigram）")
    finally:
        agent.KEY = saved["KEY"]
        agent.EMBED_MODEL = saved["MODEL"]
        agent.EMBED_DIM = saved["DIM"]
        agent.POLICY_VECS_FILE = saved["FILE"]
        agent._text_embedding = saved["EMBED"]
        retriever.set_embedder(saved["EMBEDDER"])
        shutil.rmtree(tmp, ignore_errors=True)
    return results


def report():
    stats, details = evaluate()
    print("命中率 %d/%d  精确率 %d/%d  拒答率 %d/%d" % (
        stats["hit"], stats["internal"], stats["exact"], stats["internal"],
        stats["abstain"], stats["external"]))
    for d in details:
        if not d["ok"]:
            print("  未通过 %s expect=%s got=%s" % (d["id"], d["expect"], d["got"]))
    return stats


if __name__ == "__main__":
    if "--cachecheck" in sys.argv:
        sys.exit(0 if all(cachecheck()) else 1)
    if "--calibrate" in sys.argv:
        calibrate()
    else:
        report()