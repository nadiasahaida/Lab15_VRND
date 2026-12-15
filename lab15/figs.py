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
ax[0].set_ylabel("значення"); h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, fontsize=8, loc="lower center", ncol=4, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(f"{OUT}/fig_retrieval.png", dpi=200); plt.close()

# 2. Якість судді V0–V4: загальна (відмова/передача = 1) та лише для виданих відповідей
V = ["V0", "V1", "V2", "V3", "V4"]; names = ["V0\nдо", "V1\n+двомовний\nпошук", "V2\n+p2 +verify", "V3\n+verify\n+запобіжники", "V4\n+p2 +запобіжн.\nбез verify"]
fig, ax = plt.subplots(figsize=(8, 3.6)); w = 0.36
m = [S["variants"][v]["overall"][0] for v in V]; lo = [S["variants"][v]["overall"][0] - S["variants"][v]["overall"][1] for v in V]; hi = [S["variants"][v]["overall"][2] - S["variants"][v]["overall"][0] for v in V]
ax.bar([i - w / 2 for i in range(5)], m, w, yerr=[lo, hi], capsize=2, color="#5b7fa6", label="усі питання (відмова/передача людині = 1)")
m2 = [S["variants"][v]["overall_delivered"][0] for v in V]; lo2 = [S["variants"][v]["overall_delivered"][0] - S["variants"][v]["overall_delivered"][1] for v in V]; hi2 = [S["variants"][v]["overall_delivered"][2] - S["variants"][v]["overall_delivered"][0] for v in V]
ax.bar([i + w / 2 for i in range(5)], m2, w, yerr=[lo2, hi2], capsize=2, color="#2a7f62", label="лише видані відповіді")
for i, v in enumerate(V): ax.text(i + w / 2, 1.1, f'n={S["variants"][v]["delivered_n"]}', ha="center", fontsize=7, color="white")
ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7); ax.set_ylim(1, 5.9); ax.set_ylabel("оцінка судді, 1–5"); ax.legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_quality.png", dpi=200); plt.close()

# 3. Затримка і вартість
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
x = range(5); ax[0].bar(x, [S["variants"][v]["ms_median"] / 1000 for v in V], color="#5b7fa6", label="медіана"); ax[0].plot(x, [S["variants"][v]["ms_p95"] / 1000 for v in V], "o-", color="#c0392b", label="p95")
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(V); ax[0].set_ylabel("с на запит (T4)"); ax[0].set_title("Затримка"); ax[0].legend(fontsize=8)
ax[1].bar(x, [S["variants"][v]["usd_per_1000"] for v in V], color="#c9a227"); ax[1].set_xticks(list(x)); ax[1].set_xticklabels(V); ax[1].set_ylabel("$ за 1000 запитів"); ax[1].set_title("Вартість (умовні ціни ЛР13)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_cost.png", dpi=200); plt.close()

# 4. Впевненість V4: передані людині проти виданих (добра/погана за суддею)
import csv
rows = list(csv.DictReader(open(f"{OUT}/v4_conf.csv")))
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for r in rows:
    y = {"0": 1, "1": 0}[r["bad"]]
    ax.scatter(float(r["conf"]), y + (__import__("zlib").crc32(r["id"].encode()) % 9 - 4) * 0.03, s=26, color="#c0392b" if r["handoff"] == "1" else "#2a7f62", alpha=.8, edgecolors="none")
ax.axvline(0.6, color="k", ls="--", lw=1); ax.text(0.61, 1.35, "поріг τ = 0,6", fontsize=8)
ax.set_yticks([0, 1]); ax.set_yticklabels(["погана відповідь\n(за суддею)", "добра відповідь\n(за суддею)"]); ax.set_xlabel("впевненість системи"); ax.set_ylim(-0.5, 1.6)
ax.scatter([], [], color="#c0392b", label="передано людині"); ax.scatter([], [], color="#2a7f62", label="видано"); ax.legend(fontsize=8, loc="upper left", frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_confidence.png", dpi=200); plt.close()
print("рисунки збережено")
