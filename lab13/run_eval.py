# -*- coding: utf-8 -*-
"""Крок 1: прогін золотого набору через конфігурації A (без реранку) і B (з реранком).
Запуск:  python -m lab13.run_eval --lr12 /content/LR12 --golden golden/golden_v1.jsonl --out results"""
import argparse, json, os, platform, statistics, sys, time
from . import config13 as C13
from .pipeline import Pipeline, load_golden


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lr12", default="/content/LR12"); ap.add_argument("--golden", default="golden/golden_v1.jsonl")
    ap.add_argument("--out", default="results"); ap.add_argument("--no-llm", action="store_true"); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); C13.seed_all()
    G = load_golden(a.golden); P = Pipeline(a.lr12, need_llm=not a.no_llm, need_rerank=True)
    # прогрів (перший виклик моделей повільніший і спотворив би медіану)
    P.retrieve("тест", True); P.retrieve("тест", False)
    if P.llm: P.answer("Що таке DICOM?", False)
    meta = {"golden_version": C13.GOLDEN_VERSION, "n_questions": len(G), "seed": C13.SEED, "k_eval": C13.K_EVAL, "k_ctx": C13.K_CTX,
            "rerank_model": C13.RERANK_MODEL if C13.RERANK_BACKEND != "stub" else "stub", "rerank_candidates": C13.RERANK_CANDIDATES,
            "embed_backend": P.s.embed_backend, "emb_model": P.s.emb_model, "llm_backend": P.s.llm_backend, "llm_model": P.s.llm_model,
            "python": platform.python_version(), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import torch, transformers, sentence_transformers
        meta.update(torch=torch.__version__, transformers=transformers.__version__, sentence_transformers=sentence_transformers.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    except Exception: pass
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"), ensure_ascii=False, indent=1)
    for cfg, rr in (("A", False), ("B", True)):
        rows = []
        for i, g in enumerate(G, 1):
            ts = []
            for _ in range(a.reps):                       # повторні виміри часу пошуку (стабільна медіана)
                r, tm = P.retrieve(g["question"], rr, C13.K_EVAL); ts.append((tm["t_dense_ms"], tm["t_rerank_ms"]))
            row = {"id": g["id"], "type": g["type"], "config": cfg, "retrieved": [c["id"] for c in r],
                   "scores": [c.get("rerank_score", c["score"]) for c in r],
                   "t_dense_ms": statistics.median(x[0] for x in ts), "t_rerank_ms": statistics.median(x[1] for x in ts)}
            if P.llm:
                out = P.answer(g["question"], rr); out.pop("t_dense_ms"); out.pop("t_rerank_ms"); row.update(out)
            rows.append(row)
            print(cfg, i, g["id"], row["retrieved"][:3], "refused" if row.get("refused") else "", flush=True)
        with open(os.path.join(a.out, f"run_{cfg}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("збережено у", a.out)
    return P


if __name__ == "__main__":
    main()
