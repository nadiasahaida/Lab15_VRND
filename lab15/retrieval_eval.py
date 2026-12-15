# -*- coding: utf-8 -*-
"""ЛР15 / Результат 2: порівняння варіантів пошуку на золотому наборі v1.0 і контрольному (holdout) v1.1.
Запуск: python -m lab15.retrieval_eval --out results15"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.getcwd())
from app.config import Settings
from app.vector_store import VectorStore
from app.reranker import make_reranker
from app.retrieval import retrieve, decompose
from app.translate import make_translator

MODES = {"A: dense (baseline)": ("dense", 4), "B: dense20+rerank": ("rerank", 4),
         "BI: двомовний+RRF": ("bilingual_rrf", 4), "BIR: двомовний+rerank": ("bilingual_rerank", 4)}
if os.getenv("EVAL_DECOMP"): MODES.update({"D: розбиття+RRF": ("decomp_rrf", 4), "DR: розбиття+rerank+RRF": ("decomp_rerank", 4)})


class CachedRR:
    """Кеш оцінок реранкера (питання, текст): конфігурації B та DR перевикористовують однакові пари."""
    def __init__(self, rr): self.rr, self.c, self.calls = rr, {}, 0
    def score(self, q, texts):
        miss = [t for t in texts if (q, t) not in self.c]
        if miss:
            self.calls += len(miss)
            for t, v in zip(miss, self.rr.score(q, miss)): self.c[(q, t)] = v
        return [self.c[(q, t)] for t in texts]


def load(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def per_question(vs, rr, tr, G, mode, k):
    rows = []
    for g in G:
        if g["type"] not in ("simple", "multi"): continue
        ts = []
        for _ in range(1):
            t = time.perf_counter(); got, qs = retrieve(vs, g["question"], 5, mode, rr, 20, tr); ts.append((time.perf_counter() - t) * 1000)
        ids = [c["id"] for c in got]; rel = set(g["relevant_chunks"])
        rk = next((i + 1 for i, c in enumerate(ids) if c in rel), None)
        rows.append({"id": g["id"], "type": g["type"], "n_sub": len(qs) if len(qs) == 1 else len(qs) - 1,
                     "r1": len(rel & set(ids[:1])) / len(rel), "r3": len(rel & set(ids[:3])) / len(rel), "r5": len(rel & set(ids[:5])) / len(rel),
                     "r4": len(rel & set(ids[:4])) / len(rel), "mrr": 1 / rk if rk else 0.0, "all5": float(rel <= set(ids[:5])), "all4": float(rel <= set(ids[:4])),
                     "ms": float(np.median(ts)), "got": ids})
    return rows


def boot_ci(x, n=2000, seed=42):
    r = np.random.default_rng(seed); x = np.asarray(x, float)
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results15"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = Settings.from_env(); s.graph_backend = "off"
    vs = VectorStore(s.data_dir, s); rr = CachedRR(make_reranker(s)); tr = make_translator(s)
    sets = {"golden_v1.0": load("golden/golden_v1.jsonl"), "holdout_v1.1": load("golden/golden_v1_1_holdout.jsonl")}
    res = {}
    for sname, G in sets.items():
        retrieve(vs, "тест", 4, "bilingual_rerank", rr, 20, tr)
        for mname, (mode, k) in MODES.items():
            res[(sname, mname)] = per_question(vs, rr, tr, G, mode, k)
    out = {}
    metrics = ["r1", "r3", "r5", "mrr", "all5"]
    base_name = "A: dense (baseline)"
    for sname in sets:
        for mname in MODES:
            rows = res[(sname, mname)]; mt = {}
            for m in metrics: mt[m] = boot_ci([r[m] for r in rows])
            multi = [r for r in rows if r["type"] == "multi"]
            mt["all5_multi"] = boot_ci([r["all5"] for r in multi]); mt["all4_multi"] = boot_ci([r["all4"] for r in multi])
            mt["ms_median"] = float(np.median([r["ms"] for r in rows])); mt["n"] = len(rows); mt["n_multi"] = len(multi)
            # парна різниця з baseline (bootstrap по питаннях)
            b = res[(sname, base_name)]; d = {}
            for m in ["r5", "mrr", "all5"]:
                diff = np.array([x[m] - y[m] for x, y in zip(rows, b)])
                d[m] = boot_ci(diff, seed=7)
            mt["delta_vs_A"] = d
            out[f"{sname}|{mname}"] = mt
        for mname in MODES:
            print(sname, mname,flush=True) if False else print(sname, mname, {k: (round(v[0], 3) if isinstance(v, tuple) else v) for k, v in out[f"{sname}|{mname}"].items() if k != "delta_vs_A"})
    json.dump({"metrics": out, "rows": {f"{k[0]}|{k[1]}": v for k, v in res.items()}}, open(os.path.join(a.out, "retrieval_results.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
