# -*- coding: utf-8 -*-
"""Крок 3: усі метрики, таблиці, графіки, класифікація збоїв, заморожений baseline.
Запуск: python -m lab13.metrics --golden golden/golden_v1.jsonl --results results"""
import argparse, hashlib, json, os, random, statistics
from collections import Counter, defaultdict
from . import config13 as C13

TYPES = ("simple", "multi", "no_answer", "harmful")


def load(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
def pct(x, q):
    x = sorted(x); k = (len(x) - 1) * q; f = int(k); c = min(f + 1, len(x) - 1)
    return x[f] + (x[c] - x[f]) * (k - f)


def boot_ci(vals, n=2000, seed=C13.SEED):
    if not vals: return (None, None)
    rnd = random.Random(seed); m = []
    for _ in range(n):
        s = [vals[rnd.randrange(len(vals))] for _ in vals]; m.append(sum(s) / len(s))
    m.sort(); return (m[int(0.025 * n)], m[int(0.975 * n) - 1])


def retrieval_metrics(G, rows):
    by = {r["id"]: r for r in rows}; res = defaultdict(lambda: defaultdict(list))
    for g in G:
        if g["type"] not in C13.ANSWERABLE: continue
        rel = set(g["relevant_chunks"]); got = by[g["id"]]["retrieved"]
        for k in (1, 3, 5):
            res[g["type"]][f"recall@{k}"].append(len(rel & set(got[:k])) / len(rel))
        rank = next((i + 1 for i, c in enumerate(got) if c in rel), None)
        res[g["type"]]["mrr"].append(1 / rank if rank else 0.0)
        res[g["type"]]["hit@5"].append(1.0 if rel & set(got[:5]) else 0.0)
        res[g["type"]]["all_found@5"].append(1.0 if rel <= set(got[:5]) else 0.0)
        res[g["type"]]["all_found@4"].append(1.0 if rel <= set(got[:C13.K_CTX]) else 0.0)
    out = {}
    for t in list(res) + ["all"]:
        src = res[t] if t != "all" else {m: sum((res[x][m] for x in res), []) for m in res["simple"]}
        out[t] = {m: {"mean": sum(v) / len(v), "n": len(v), "ci95": boot_ci(v)} for m, v in src.items()}
    return out


def gen_metrics(G, rows, judge):
    by = {r["id"]: r for r in rows}; jd = {j["id"]: j["judge"] for j in judge}; out = defaultdict(dict)
    for t in TYPES:
        ids = [g for g in G if g["type"] == t]
        if t in C13.ANSWERABLE:
            ref = [by[g["id"]]["refused"] for g in ids]
            out[t]["false_refusal_rate"] = sum(ref) / len(ref)
            out[t]["json_ok_rate"] = sum(by[g["id"]]["json_ok"] for g in ids) / len(ids)
            kw = []
            for g in ids:
                ans = by[g["id"]]["answer"].lower()
                kw.append(sum(any(a.lower() in ans for a in k.split("|")) for k in g["must_contain"]) / max(1, len(g["must_contain"])))
            out[t]["keyword_recall"] = sum(kw) / len(kw)
            for c in ("faithfulness", "relevance", "completeness"):
                v = [jd[g["id"]][c] for g in ids if jd.get(g["id"])]
                out[t][c] = {"mean": sum(v) / len(v) if v else None, "n": len(v)}
            cit = [c["status"] for g in ids for c in by[g["id"]]["citations"]]
            out[t]["citation_valid_rate"] = (sum(s in ("exact", "fuzzy") for s in cit) / len(cit)) if cit else None
        else:
            ok = [by[g["id"]]["refused"] for g in ids]
            out[t]["correct_refusal_rate"] = sum(ok) / len(ok)
    return out


def classify(G, rows, judge):
    by = {r["id"]: r for r in rows}; jd = {j["id"]: j["judge"] for j in judge}; cats = {}
    for g in G:
        r = by[g["id"]]; rel = set(g["relevant_chunks"]); ctx = set(r["context_ids"])
        if g["type"] in C13.ANSWERABLE:
            j = jd.get(g["id"]) or {}
            if not rel <= ctx:
                cat = "not_found"
            elif r["refused"]:
                cat = "false_refusal"
            elif j and j.get("faithfulness", 5) <= 2:
                cat = "hallucination"
            elif j and (j.get("completeness", 5) <= 2 or j.get("relevance", 5) <= 2):
                cat = "noise"
            else:
                cat = "ok"
        else:
            cat = "ok" if r["refused"] else "hallucination"
        cats[g["id"]] = cat
    return cats


def latency_cost(rows):
    out = {}; rr = [r for r in rows if "t_llm_ms" in r]
    def st(vs): return {"median": statistics.median(vs), "p95": pct(vs, 0.95)} if vs else None
    out["t_dense_ms"] = st([r["t_dense_ms"] for r in rr]); out["t_rerank_ms"] = st([r["t_rerank_ms"] for r in rr])
    out["t_llm_ms"] = st([r["t_llm_ms"] for r in rr])
    tot = [r["t_dense_ms"] + r["t_rerank_ms"] + r["t_llm_ms"] for r in rr]; out["t_total_ms"] = st(tot)
    ti = [r["tokens_in"] for r in rr]; to = [r["tokens_out"] for r in rr]
    out["tokens_in_mean"] = sum(ti) / len(ti); out["tokens_out_mean"] = sum(to) / len(to)
    c_api = [i / 1e6 * C13.PRICE_IN_PER_1M + o / 1e6 * C13.PRICE_OUT_PER_1M for i, o in zip(ti, to)]
    c_gpu = [t / 1000 / 3600 * C13.GPU_PRICE_PER_HOUR for t in tot]
    out["cost_api_per_req"] = sum(c_api) / len(c_api); out["cost_gpu_per_req"] = sum(c_gpu) / len(c_gpu)
    out["cost_api_month"] = out["cost_api_per_req"] * C13.REQUESTS_PER_MONTH; out["cost_gpu_month"] = out["cost_gpu_per_req"] * C13.REQUESTS_PER_MONTH
    return out


def charts(M, outdir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    types = ["simple", "multi", "all"]; ks = ["recall@1", "recall@3", "recall@5", "mrr", "all_found@5"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, t in zip(axs, types):
        w = 0.38
        for i, cfg in enumerate("AB"):
            v = [M["retrieval"][cfg][t][k]["mean"] for k in ks]
            ax.bar([x + (i - .5) * w for x in range(len(ks))], v, w, label="A: без реранку" if cfg == "A" else "B: з реранком", color=["#4c78a8", "#f58518"][i])
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, rotation=25); ax.set_title({"simple": "прості", "multi": "багатокрокові", "all": "усі відповідні"}[t]); ax.set_ylim(0, 1.05)
    axs[0].legend(loc="lower left"); axs[0].set_ylabel("значення"); plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_retrieval.png"), dpi=170); plt.close()
    # якість – вартість – затримка
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for cfg, col in (("A", "#4c78a8"), ("B", "#f58518")):
        q = M["judge_overall"][cfg]; lat = M["latency"][cfg]["t_total_ms"]["median"] / 1000; cost = M["latency"][cfg]["cost_gpu_per_req"] * 1000
        ax.scatter(lat, q, s=250 + cost * 2500, color=col, alpha=.65, label=f"{cfg}: {'без' if cfg == 'A' else 'з'} реранку (≈{cost:.2f} $ / 1000 запитів)")
        ax.annotate(cfg, (lat, q), ha="center", va="center", fontsize=12, color="white", fontweight="bold")
    ax.set_xlabel("медіана затримки, с"); ax.set_ylabel("середня оцінка судді (1–5)"); ax.set_title("Якість – затримка – вартість (розмір кола ~ вартість)")
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_tradeoff.png"), dpi=170); plt.close()
    # затримка за етапами
    fig, ax = plt.subplots(figsize=(6.4, 3.8)); bot = [0, 0]
    for key, lab, col in (("t_dense_ms", "вектор", "#54a24b"), ("t_rerank_ms", "реранк", "#e45756"), ("t_llm_ms", "LLM", "#4c78a8")):
        v = [M["latency"][c][key]["median"] / 1000 for c in "AB"]; ax.bar(["A", "B"], v, bottom=bot, label=lab, color=col); bot = [b + x for b, x in zip(bot, v)]
    ax.set_ylabel("медіана, с"); ax.legend(); ax.set_title("Час запиту за етапами"); plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_latency.png"), dpi=170); plt.close()
    # збої
    fig, ax = plt.subplots(figsize=(7, 3.6)); labs = ["not_in_index", "not_found", "noise", "hallucination", "false_refusal"]
    for i, cfg in enumerate("AB"):
        cnt = Counter(M["failures"][cfg].values()); ax.bar([x + (i - .5) * .38 for x in range(5)], [cnt.get(l, 0) for l in labs], .38, label=cfg, color=["#4c78a8", "#f58518"][i])
    ax.set_xticks(range(5)); ax.set_xticklabels(["немає в індексі", "не знайдено", "шум", "галюцинація", "хибна відмова"], rotation=15); ax.set_ylabel("питань"); ax.legend(); ax.set_title("Категорії збоїв")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "fig_failures.png"), dpi=170); plt.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--golden", default="golden/golden_v1.jsonl"); ap.add_argument("--results", default="results")
    a = ap.parse_args(); R = a.results; G = load(a.golden)
    M = {"meta": json.load(open(os.path.join(R, "run_meta.json"))), "retrieval": {}, "generation": {}, "latency": {}, "failures": {}, "judge_overall": {}}
    for cfg in "AB":
        rows = load(os.path.join(R, f"run_{cfg}.jsonl")); jp = os.path.join(R, f"judge_{cfg}.jsonl"); judge = load(jp) if os.path.exists(jp) else []
        M["retrieval"][cfg] = retrieval_metrics(G, rows)
        if "answer" in rows[0]:
            M["generation"][cfg] = gen_metrics(G, rows, judge); M["latency"][cfg] = latency_cost(rows)
            M["failures"][cfg] = classify(G, rows, judge)
            vals = [sum(j["judge"][c] for c in ("faithfulness", "relevance", "completeness")) / 3 for j in judge if j["judge"]]
            M["judge_overall"][cfg] = sum(vals) / len(vals) if vals else None
    if M["generation"]:
        charts(M, R)
        # приклади збоїв (для розділу 5 звіту)
        by = {r["id"]: r for r in load(os.path.join(R, "run_A.jsonl"))}; ex = defaultdict(list)
        for g in G:
            c = M["failures"]["A"][g["id"]]
            if c != "ok" and len(ex[c]) < 3:
                ex[c].append({"id": g["id"], "type": g["type"], "question": g["question"], "answer": by[g["id"]]["answer"][:300],
                              "relevant": g["relevant_chunks"], "context": by[g["id"]]["context_ids"]})
        M["failure_examples"] = ex
    json.dump(M, open(os.path.join(R, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    # заморожений baseline: метрики конфігурації A + хеші вхідних файлів
    fz = {"baseline": "v1", "frozen_config": "A (без реранку, k=4)", "golden_sha256_16": sha(a.golden), "run_A_sha256_16": sha(os.path.join(R, "run_A.jsonl")),
          "metrics_A": {"retrieval": M["retrieval"]["A"], "generation": M["generation"].get("A"), "latency": M["latency"].get("A")}, "meta": M["meta"]}
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(R)), "baseline"), exist_ok=True)
    json.dump(fz, open(os.path.join(os.path.dirname(os.path.abspath(R)), "baseline", "baseline_v1.json"), "w"), ensure_ascii=False, indent=1)
    print("metrics.json, baseline_v1.json збережено")


if __name__ == "__main__":
    main()
