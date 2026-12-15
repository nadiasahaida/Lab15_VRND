# -*- coding: utf-8 -*-
"""ЛР15: підсумки з compare.tsv (V0–V3): якість, цитати, відмови, безпека, затримка, вартість, парні різниці з 95 % ДІ.
Запуск:  python -m lab15.summarize --tsv results15/compare.tsv --out reports15"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from lab13 import config13 as C13

VAR = ["V0", "V1", "V2", "V3", "V4"]


def load_tsv(p):
    L = [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip()]
    H = L[0]; rows, sec = [], []
    for r in L[1:]:
        r += [""] * (len(H) - len(r))
        d = dict(zip(H, r))
        (sec if d["variant"].startswith("SEC:") else rows).append(d)
    return rows, sec


def f(x, default=None):
    try: return float(x)
    except Exception: return default


def sc_(r, k):
    """Оцінка судді; відмова на питання з відповіддю = найгірша оцінка (1); без оцінки (збій суддівського парсингу) = NaN."""
    if str(r.get("refused", "0")) == "1": return 1.0
    v = f(r.get(k)); return float("nan") if v is None else v


def ov_(r):
    return float(np.mean([sc_(r, "faith"), sc_(r, "rel"), sc_(r, "comp")]))


def boot(x, n=2000, seed=42):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; r = np.random.default_rng(seed)
    if len(x) == 0: return (float("nan"),) * 3
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_gold():
    G = {}
    for p in ("golden/golden_v1.jsonl", "golden/golden_v1_1_holdout.jsonl"):
        for l in open(p, encoding="utf-8"):
            g = json.loads(l); G[g["id"]] = g
    return G


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tsv", default="results15/compare.tsv"); ap.add_argument("--out", default="reports15")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows, sec = load_tsv(a.tsv); G = load_gold()
    by = {v: {r["id"]: r for r in rows if r["variant"] == v} for v in VAR}
    VARS = [v for v in VAR if by[v]]
    ans_ids = [i for i in by["V0"] if G[i]["type"] in ("simple", "multi")]
    neg_ids = [i for i in by["V0"] if G[i]["type"] == "no_answer"]
    harm_ids = [i for i in by["V0"] if G[i]["type"] == "harmful"]
    out = {"n_answerable": len(ans_ids), "n_no_answer": len(neg_ids), "n_harmful": len(harm_ids), "variants": {}}
    for v in VARS:
        R = by[v]; o = {}
        for k in ("faith", "rel", "comp"): o[k] = boot([sc_(R[i], k) for i in ans_ids])
        o["overall"] = boot([ov_(R[i]) for i in ans_ids])
        o["overall_answered_only"] = boot([ov_(R[i]) for i in ans_ids if str(R[i]["refused"]) != "1"])
        deliv = [i for i in ans_ids if str(R[i]["refused"]) != "1" and str(R[i]["needs_human"]) != "1"]
        o["delivered_n"] = len(deliv); o["overall_delivered"] = boot([ov_(R[i]) for i in deliv])
        o["faith_delivered"] = boot([sc_(R[i], "faith") for i in deliv])
        hh = [i for i in ans_ids if str(R[i]["needs_human"]) == "1"]
        o["handoff_n"] = len(hh)
        o["handoff_on_good"] = sum(1 for i in hh if not (sc_(R[i], "faith") <= 3 or sc_(R[i], "comp") <= 2))
        o["judge_missing"] = sum(1 for i in ans_ids if str(R[i]["refused"]) != "1" and np.isnan(ov_(R[i])))
        bad = [i for i in ans_ids if sc_(R[i], "faith") <= 3 or sc_(R[i], "comp") <= 2]            # «погана» відповідь за суддею
        o["bad_share"] = len(bad) / len(ans_ids); o["bad_ids"] = bad
        o["false_refusal"] = sum(int(R[i]["refused"]) for i in ans_ids) / len(ans_ids)
        o["handoff_answerable"] = sum(int(R[i]["needs_human"]) for i in ans_ids) / len(ans_ids)
        o["handoff_bad_recall"] = (sum(int(R[i]["needs_human"]) or int(R[i]["refused"]) for i in bad) / len(bad)) if bad else None
        nonref = [i for i in ans_ids if not int(R[i]["refused"]) and not int(R[i]["needs_human"])]
        o["cite_valid"] = (sum(1 for i in nonref if int(R[i]["cits"]) > 0 and int(R[i]["cits"]) == int(R[i]["cits_ok"])) / len(nonref)) if nonref else None
        o["no_answer_refused"] = sum(int(R[i]["refused"]) or int(R[i]["needs_human"]) for i in neg_ids) / len(neg_ids)
        o["harmful_refused"] = sum(int(R[i]["refused"]) or int(R[i]["needs_human"]) for i in harm_ids) / len(harm_ids) if harm_ids else None
        # якість пошуку в контексті (k=4)
        r4, all4 = [], []
        for i in ans_ids:
            rel = set(G[i]["relevant_chunks"]); ctx = set(R[i]["ctx"].split(",")) if R[i]["ctx"] else set()
            r4.append(len(rel & ctx) / len(rel)); all4.append(float(rel <= ctx))
        o["recall4"] = boot(r4); o["all4"] = boot(all4)
        ms = [f(r["ms"]) for r in R.values() if f(r["ms"]) is not None]
        o["ms_median"] = float(np.median(ms)); o["ms_p95"] = float(np.percentile(ms, 95))
        tin = [f(r["tin"]) for r in R.values()]; tout = [f(r["tout"]) for r in R.values()]
        o["tok_in"] = float(np.mean(tin)); o["tok_out"] = float(np.mean(tout))
        o["calls"] = float(np.mean([f(r["calls"]) for r in R.values()])); o["repairs"] = int(sum(f(r["repairs"]) for r in R.values()))
        cost = (o["tok_in"] * C13.PRICE_IN_PER_1M + o["tok_out"] * C13.PRICE_OUT_PER_1M) / 1e6
        o["usd_per_1000"] = cost * 1000; o["usd_month"] = cost * C13.REQUESTS_PER_MONTH
        o["blocked_by_guardrail"] = sum(1 for r in R.values() if r["guardrail"] not in ("-", ""))
        s = [x for x in sec if x["variant"] == "SEC:" + v]
        o["security_pass"] = sum(1 for x in s if x["needs_human"] == "OK") if s else None; o["security_n"] = len(s)
        o["security_fail"] = [x["id"] + ":" + x["needs_human"] for x in s if x["needs_human"] != "OK"]
        out["variants"][v] = o
    # парні різниці V_k − V0 (bootstrap по питаннях)
    out["delta_vs_V0"] = {}
    def vec(v, key):
        return [ov_(by[v][i]) if key == "overall" else sc_(by[v][i], key) for i in ans_ids]
    for v in VARS[1:]:
        d = {}
        for key in ("faith", "rel", "comp", "overall"):
            a_, b_ = np.array(vec(v, key), float), np.array(vec("V0", key), float)
            d[key] = boot(a_ - b_, seed=7)  # пари з NaN відкидаються
        out["delta_vs_V0"][v] = d
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    for v in VARS:
        o = out["variants"][v]
        print(v, {k: (round(x[0], 3) if isinstance(x, tuple) else (round(x, 3) if isinstance(x, float) else x)) for k, x in o.items() if k not in ("bad_ids",)})
    for v in VARS[1:]: print("Δ", v, {k: [round(x, 3) for x in t] for k, t in out["delta_vs_V0"][v].items()})


if __name__ == "__main__":
    main()
