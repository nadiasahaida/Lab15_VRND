# -*- coding: utf-8 -*-
"""Рисунки для звіту ЛР15 з reports15/summary.json і reports15/retrieval_summary.json."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
OUT = sys.argv[1] if len(sys.argv) > 1 else "reports15"
R = json.load(open(f"{OUT}/retrieval_summary.json")); S = json.load(open(f"{OUT}/summary.json"))
C = {"A": "#8c8c8c", "B": "#5b7fa6", "BI": "#c9a227", "BIR": "#2a7f62"}

# 1. Пошук: recall@5 і all_found@5 для A, B, BI, BIR на двох наборах
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a_, (sn, title) in zip(ax, (("golden_v1.0", "Золотий набір v1.0 (n=22)"), ("holdout_v1.1", "Контрольний набір v1.1 (n=21)"))):
    mets = [("r5", "recall@5"), ("all5", "all_found@5"), ("mrr", "MRR")]
    w = 0.2
    for j, k in enumerate(("A", "B", "BI", "BIR")):
        a_.bar([i + (j - 1.5) * w for i in range(3)], [R[sn][k][m] for m, _ in mets], w, label={"A": "A: dense (до)", "B": "B: +реранкер", "BI": "BI: +переклад (RRF)", "BIR": "BIR: переклад+реранкер (після)"}[k], color=C[k])
    a_.set_xticks(range(3)); a_.set_xticklabels([n for _, n in mets]); a_.set_title(title); a_.set_ylim(0, 1.08)
ax[0].set_ylabel("значення"); ax[1].legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_retrieval.png", dpi=200); plt.close()

# 2. Якість судді V0–V3 з довірчими інтервалами
V = ["V0", "V1", "V2", "V3"]; names = ["V0 до", "V1 +пошук", "V2 +промпт p2\n+перевірка цитат", "V3 +запобіжники"]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); w = 0.25
for j, (k, lab, col) in enumerate((("faith", "вірність контексту", "#2a7f62"), ("rel", "релевантність", "#5b7fa6"), ("comp", "повнота", "#c9a227"))):
    m = [S["variants"][v][k][0] for v in V]; lo = [S["variants"][v][k][0] - S["variants"][v][k][1] for v in V]; hi = [S["variants"][v][k][2] - S["variants"][v][k][0] for v in V]
    ax.bar([i + (j - 1) * w for i in range(4)], m, w, yerr=[lo, hi], capsize=2, label=lab, color=col)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(1, 5.2); ax.set_ylabel("оцінка судді, 1–5"); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_quality.png", dpi=200); plt.close()

# 3. Затримка і вартість
fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
ax[0].bar(names, [S["variants"][v]["ms_median"] / 1000 for v in V], color="#5b7fa6", label="медіана"); ax[0].plot(range(4), [S["variants"][v]["ms_p95"] / 1000 for v in V], "o-", color="#c0392b", label="p95")
ax[0].set_ylabel("с на запит"); ax[0].set_title("Затримка (T4)"); ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", labelsize=6)
ax[1].bar(names, [S["variants"][v]["usd_per_1000"] for v in V], color="#c9a227"); ax[1].set_ylabel("$ за 1000 запитів"); ax[1].set_title("Вартість (умовні ціни ЛР13)"); ax[1].tick_params(axis="x", labelsize=6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_cost.png", dpi=200); plt.close()
print("рисунки збережено")
