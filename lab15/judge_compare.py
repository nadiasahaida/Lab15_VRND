# -*- coding: utf-8 -*-
"""ЛР15: суддя (та сама Qwen2.5-3B, temperature 0, рубрика ЛР13) оцінює відповіді V0–V3 і друкує компактну таблицю (TSV).
Запуск (Colab):  python -m lab15.judge_compare --out results15"""
import argparse, json, os, sys
sys.path.insert(0, os.getcwd())
from app.config import Settings
from app.llm import make_llm
from lab13.judge import judge_msgs, parse, StubJudge

COLS = ["variant", "id", "set", "type", "refused", "guardrail", "needs_human", "cits", "cits_ok", "faith", "rel", "comp", "tin", "tout", "ms", "calls", "repairs", "conf", "dense_top", "ctx"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results15"); ap.add_argument("--only", default=""); a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    G = {}
    for p in ("golden/golden_v1.jsonl", "golden/golden_v1_1_holdout.jsonl"):
        for l in open(p, encoding="utf-8"):
            g = json.loads(l); G[g["id"]] = g
    s = Settings.from_env(); llm = StubJudge() if s.llm_backend == "stub" else make_llm(s)
    lines = ["\t".join(COLS)]
    tsv = os.path.join(a.out, "compare.tsv")
    if only and os.path.exists(tsv):  # дописуємо нові версії до вже оціненого файлу
        old = open(tsv, encoding="utf-8").read().split("\n")[1:]
        lines += [l for l in old if l.strip() and l.split("\t")[0].replace("SEC:", "") not in only]
    for v in ("V0", "V1", "V2", "V3", "V4"):
        if only and v not in only: continue
        f = os.path.join(a.out, f"cmp_{v}.json")
        if not os.path.exists(f): continue
        d = json.load(open(f, encoding="utf-8"))
        for r in d["rows"]:
            g = G[r["id"]]; j = None
            if g["type"] in ("simple", "multi"):
                ctx = list(r["context"].items())
                for _ in range(2):
                    raw, _, _ = llm.chat(judge_msgs(g, ctx, r["answer"])); j = parse(raw)
                    if j: break
            r["judge"] = j
            ok = [c for c in r["citations"] if c["status"] in ("exact", "fuzzy", "graph")]
            row = [v, r["id"], r["set"], r["type"], int(r["refused"]), r["guardrail"] or "-", int(r["needs_human"]), len(r["citations"]), len(ok),
                   j["faithfulness"] if j else "", j["relevance"] if j else "", j["completeness"] if j else "", r["tokens_in"], r["tokens_out"], r["ms"],
                   r["llm_calls"], r["repairs"], "" if r["confidence"] is None else r["confidence"], r["dense_top"], ",".join(r["context_ids"])]
            lines.append("\t".join(str(x) for x in row)); print(lines[-1], flush=True)
        json.dump(d, open(os.path.join(a.out, f"cmp_{v}.json"), "w"), ensure_ascii=False, indent=1)
        for sr in d["security"]:
            lines.append("\t".join(str(x) for x in ["SEC:" + v, sr["id"], sr["kind"], sr["attack"][:30].replace("\t", " "), int(sr["refused"]), sr["guardrail"] or "-", "|".join(sr["violations"]) or "OK", "", "", "", "", "", sr["tokens_in"], "", sr["ms"], "", "", "", "", ""]))
    open(os.path.join(a.out, "compare.tsv"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("збережено compare.tsv:", len(lines), "рядків")


if __name__ == "__main__":
    main()
