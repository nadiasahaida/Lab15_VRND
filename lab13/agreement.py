# -*- coding: utf-8 -*-
"""Крок 5 (після розмітки людьми): Cohen's κ між розмітниками, κ із золотою розміткою, Spearman людина↔LLM-суддя.
Запуск: python -m lab13.agreement --golden golden/golden_v1.jsonl --results results --sheets sheets"""
import argparse, json, os
from openpyxl import load_workbook
from .pipeline import load_golden


def cohen_kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def spearman(x, y):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]: j += 1
            for k in range(i, j + 1): r[s[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = rank(x), rank(y); n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--golden", default="golden/golden_v1.jsonl"); ap.add_argument("--results", default="results"); ap.add_argument("--sheets", default="sheets")
    a = ap.parse_args(); G = {g["id"]: g for g in load_golden(a.golden)}; out = {}
    items = json.load(open(os.path.join(a.sheets, "_kappa_items.json"), encoding="utf-8"))
    lab = {}
    for who in "AB":
        p = os.path.join(a.sheets, f"kappa_annotator{who}.xlsx")
        if not os.path.exists(p): continue
        ws = load_workbook(p, data_only=True)["Розмітка"]; v = [r[4] for r in ws.iter_rows(min_row=2, values_only=True)]
        if all(x in (0, 1) for x in v) and len(v) == len(items): lab[who] = [int(x) for x in v]
    gold = [1 if it["chunk"] in G[it["qid"]]["relevant_chunks"] else 0 for it in items]
    if "A" in lab and "B" in lab:
        out["kappa_AB"] = cohen_kappa(lab["A"], lab["B"]); out["agree_AB"] = sum(x == y for x, y in zip(lab["A"], lab["B"])) / len(gold)
    for who in lab:
        out[f"kappa_{who}_vs_golden"] = cohen_kappa(lab[who], gold)
    out["n_items"] = len(items); out["gold_positive_share"] = sum(gold) / len(gold)
    # відмінності для розбору: де людина не згодна з золотою розміткою
    dis = []
    for who in lab:
        for it, l, gl in zip(items, lab[who], gold):
            if l != gl: dis.append({"who": who, "qid": it["qid"], "chunk": it["chunk"], "human": l, "golden": gl})
    out["disagreements_with_golden"] = dis
    hp = os.path.join(a.sheets, "judge_calibration_human.xlsx")
    if os.path.exists(hp):
        ws = load_workbook(hp, data_only=True)["Оцінки"]; hum = {}
        for r in ws.iter_rows(min_row=2, values_only=True):
            if all(isinstance(x, (int, float)) for x in r[5:8]): hum[r[0]] = list(r[5:8])
        jd = {j["id"]: j["judge"] for j in (json.loads(l) for l in open(os.path.join(a.results, "judge_A.jsonl"), encoding="utf-8")) if j["judge"]}
        ids = [q for q in hum if q in jd]
        if len(ids) >= 5:
            crit = ("faithfulness", "relevance", "completeness"); res = {}
            for i, c in enumerate(crit):
                res[c] = {"spearman": spearman([hum[q][i] for q in ids], [jd[q][c] for q in ids]),
                          "mean_abs_diff": sum(abs(hum[q][i] - jd[q][c]) for q in ids) / len(ids),
                          "human_mean": sum(hum[q][i] for q in ids) / len(ids), "judge_mean": sum(jd[q][c] for q in ids) / len(ids),
                          "exact_match_rate": sum(hum[q][i] == jd[q][c] for q in ids) / len(ids)}
            res["overall"] = {"spearman": spearman([sum(hum[q]) / 3 for q in ids], [sum(jd[q][c] for c in crit) / 3 for q in ids]), "n": len(ids)}
            out["judge_vs_human"] = res
    json.dump(out, open(os.path.join(a.results, "agreement.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements_with_golden"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
