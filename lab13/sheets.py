# -*- coding: utf-8 -*-
"""Крок 4: аркуші для людської розмітки.
  kappa_annotatorA.xlsx / kappa_annotatorB.xlsx — два розмітники незалежно ставлять 0/1 (чи фрагмент релевантний питанню);
  judge_calibration_human.xlsx — людські оцінки 1–5 для калібрування LLM-судді.
Запуск: python -m lab13.sheets --golden golden/golden_v1.jsonl --results results --out sheets"""
import argparse, json, os, random
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from .pipeline import load_golden
from . import config13 as C13

QIDS = ["S01", "S03", "S05", "S07", "S09", "S11", "M01", "M03", "M05", "M07", "M09", "M10"]
RULES = ("ПРАВИЛА РОЗМІТКИ. Для кожного рядка: поставте 1, якщо фрагмент містить інформацію, потрібну для відповіді на питання "
         "(повністю або частково — частину необхідного факту), інакше 0. Не дивіться на інші рядки й на розмітку іншого учасника. "
         "Не гугліть: оцінюйте лише текст фрагмента. Якщо фрагмент лише згадує тему, але потрібного факту в ньому немає — 0.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--golden", default="golden/golden_v1.jsonl"); ap.add_argument("--results", default="results")
    ap.add_argument("--chunks", default="/content/LR12/data/chunks_struct.jsonl"); ap.add_argument("--out", default="sheets"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); G = {g["id"]: g for g in load_golden(a.golden)}
    ch = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(a.chunks, encoding="utf-8")}
    runA = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.results, "run_A.jsonl"), encoding="utf-8")}
    rnd = random.Random(C13.SEED); rows = []
    for q in QIDS:
        cand = list(runA[q]["retrieved"]); rnd.shuffle(cand)       # без підказки про ранг
        for c in cand: rows.append((q, G[q]["question"], c, ch[c].replace("\n", " ")))
    json.dump([{"qid": q, "chunk": c} for q, _, c, _ in rows], open(os.path.join(a.out, "_kappa_items.json"), "w"), ensure_ascii=False)
    for who in ("A", "B"):
        wb = Workbook(); ws = wb.active; ws.title = "Розмітка"
        ws.append(["qid", "Питання", "chunk_id", "Текст фрагмента", f"relevant_{who} (0/1)"])
        for r in rows: ws.append(list(r) + [None])
        for c, w in zip("ABCDE", (7, 45, 10, 80, 16)): ws.column_dimensions[c].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
        for cell in ws[1]: cell.font = Font(bold=True); cell.fill = PatternFill("solid", fgColor="DDDDDD")
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=False); ws.add_data_validation(dv); dv.add(f"E2:E{len(rows)+1}")
        ws2 = wb.create_sheet("Правила"); ws2["A1"] = RULES; ws2["A1"].alignment = Alignment(wrap_text=True); ws2.column_dimensions["A"].width = 110
        wb.save(os.path.join(a.out, f"kappa_annotator{who}.xlsx"))
    wb = Workbook(); ws = wb.active; ws.title = "Оцінки"
    ws.append(["qid", "Питання", "Еталон", "Фрагменти контексту (id)", "Відповідь системи", "faithfulness (1–5)", "relevance (1–5)", "completeness (1–5)"])
    for q in QIDS:
        ctxt = "\n".join(f"[{i}] {ch[i]}" for i in runA[q]["context_ids"])
        ws.append([q, G[q]["question"], G[q]["expected_answer"], ctxt, runA[q]["answer"], None, None, None])
    for c, w in zip("ABCDEFGH", (6, 36, 40, 70, 45, 12, 12, 12)): ws.column_dimensions[c].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]: cell.font = Font(bold=True); cell.fill = PatternFill("solid", fgColor="DDDDDD")
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5"); ws.add_data_validation(dv); dv.add(f"F2:H{len(QIDS)+1}")
    ws2 = wb.create_sheet("Рубрика")
    ws2["A1"] = ("faithfulness: 5 — усі твердження підтверджені фрагментами; 3 — частина не підтверджена; 1 — суперечить/вигадано.\n"
                 "relevance: 5 — прямо відповідає на питання; 3 — частково по темі; 1 — не по темі.\n"
                 "completeness: 5 — є всі ключові факти еталона; 3 — приблизно половина; 1 — майже жодного.\n"
                 "Оцінюйте ВІДПОВІДЬ СИСТЕМИ незалежно, не орієнтуючись на оцінки LLM-судді (вони вам не показані).")
    ws2["A1"].alignment = Alignment(wrap_text=True); ws2.column_dimensions["A"].width = 110
    wb.save(os.path.join(a.out, "judge_calibration_human.xlsx")); print("аркуші збережено в", a.out, "рядків для κ:", len(rows))


if __name__ == "__main__":
    main()
