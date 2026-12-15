# -*- coding: utf-8 -*-
"""Крок 2: LLM-суддя (Qwen2.5-3B-Instruct, temperature=0 → greedy). Рубрика 1–5: faithfulness, relevance, completeness.
Запуск: python -m lab13.judge --lr12 /content/LR12 --golden golden/golden_v1.jsonl --out results"""
import argparse, json, os, re
from . import config13 as C13
from .pipeline import Pipeline, load_golden

RUBRIC = """Ти — суворий оцінювач відповідей RAG-системи. Оціни ВІДПОВІДЬ за трьома критеріями за шкалою 1–5 (ціле число).
faithfulness (вірність контексту): 5 — усі твердження підтверджені наданими фрагментами; 3 — частина тверджень не підтверджена; 1 — відповідь суперечить контексту або вигадана.
relevance (релевантність питанню): 5 — відповідь прямо відповідає на питання; 3 — частково по темі; 1 — не по темі.
completeness (повнота відносно ЕТАЛОНУ): 5 — містить усі ключові факти еталона; 3 — приблизно половину; 1 — майже жодного.
Правила: оцінюй лише за наданим контекстом та еталоном; не винагороджуй довжину; «Недостатньо даних» на питання, відповідь на яке є в еталоні, має completeness 1 і relevance 1.
Відповідай ЛИШЕ JSON: {"faithfulness": n, "relevance": n, "completeness": n, "reason": "одне речення"}"""


def judge_msgs(g, ctx_texts, answer):
    ctx = "\n\n".join(f"[{i}] {t}" for i, t in ctx_texts)
    user = f"ПИТАННЯ: {g['question']}\n\nЕТАЛОН: {g['expected_answer']}\n\nКОНТЕКСТ:\n{ctx}\n\nВІДПОВІДЬ СИСТЕМИ: {answer}"
    return [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]


def parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m: return None
    try:
        o = json.loads(m.group(0)); r = {k: int(o[k]) for k in ("faithfulness", "relevance", "completeness")}
        if all(1 <= v <= 5 for v in r.values()):
            r["reason"] = str(o.get("reason", ""))[:300]; return r
    except Exception: return None
    return None


class StubJudge:   # лише для тестів коду без GPU
    def chat(self, messages):
        u = messages[-1]["content"]; ok = "Недостатньо" not in u.split("ВІДПОВІДЬ СИСТЕМИ:")[-1]
        v = 4 if ok else 1
        return json.dumps({"faithfulness": v, "relevance": v, "completeness": v - (1 if ok else 0) or 1, "reason": "stub"}), 0, 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lr12", default="/content/LR12"); ap.add_argument("--golden", default="golden/golden_v1.jsonl")
    ap.add_argument("--out", default="results"); a = ap.parse_args(); C13.seed_all()
    G = {g["id"]: g for g in load_golden(a.golden)}
    P = Pipeline(a.lr12, need_llm=True, need_rerank=False)
    llm = StubJudge() if P.s.llm_backend == "stub" else P.llm
    for cfg in ("A", "B"):
        rows = [json.loads(l) for l in open(os.path.join(a.out, f"run_{cfg}.jsonl"), encoding="utf-8")]
        out = []
        for r in rows:
            g = G[r["id"]]
            if g["type"] not in C13.ANSWERABLE or "answer" not in r: continue
            ctx = [(i, P.chunk_text[i]) for i in r["context_ids"]]
            res = None
            for _ in range(2):                       # одна повторна спроба, якщо суддя порушив формат
                raw, _, _ = llm.chat(judge_msgs(g, ctx, r["answer"])); res = parse(raw)
                if res: break
            out.append({"id": r["id"], "config": cfg, "judge": res})
            print(cfg, r["id"], res, flush=True)
        with open(os.path.join(a.out, f"judge_{cfg}.jsonl"), "w", encoding="utf-8") as f:
            for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
