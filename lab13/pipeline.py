# -*- coding: utf-8 -*-
"""RAG-конвеєр для оцінювання: той самий векторний пошук, злиття контексту, промпт і LLM, що й у API ЛР 12,
плюс необов'язковий реранкер (конфігурація B)."""
import json, os, sys, time, statistics
from . import config13 as C13


def add_lr12(path):
    path = os.path.abspath(path)
    if path not in sys.path: sys.path.insert(0, path)


def load_golden(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


class StubReranker:
    """Лише для тестів без GPU: сортує за перетином основ слів."""
    def score(self, q, texts):
        from app.vector_store import words
        qw = set(words(q))
        return [len(qw & set(words(t))) / (1 + len(qw)) for t in texts]


class CEReranker:
    def __init__(self, model_id):
        import torch
        from sentence_transformers import CrossEncoder
        kw = {"max_length": 512}
        if torch.cuda.is_available(): kw["device"] = "cuda"
        self.m = CrossEncoder(model_id, **kw)
    def score(self, q, texts):
        return [float(x) for x in self.m.predict([(q, t) for t in texts], show_progress_bar=False, batch_size=16)]


class Pipeline:
    def __init__(self, lr12_dir, need_llm=True, need_rerank=True):
        add_lr12(lr12_dir)
        from app.config import Settings
        from app.vector_store import VectorStore
        self.s = Settings.from_env(); self.s.graph_backend = "off"; self.s.data_dir = os.path.join(os.path.abspath(lr12_dir), "data")
        self.vs = VectorStore(self.s.data_dir, self.s)
        self.llm = None
        if need_llm:
            from app.llm import make_llm
            self.llm = make_llm(self.s)
        self.rr = None
        if need_rerank:
            self.rr = StubReranker() if C13.RERANK_BACKEND == "stub" else CEReranker(C13.RERANK_MODEL)
        self.chunk_text = {c["id"]: c["text"] for c in self.vs.chunks}

    def retrieve(self, q, rerank=False, k=None):
        """Повертає (список фрагментів у порядку релевантності, {t_dense_ms, t_rerank_ms})."""
        k = k or C13.K_EVAL
        t = time.perf_counter()
        cand = self.vs.vector_context(q, C13.RERANK_CANDIDATES if rerank else k)
        t_dense = (time.perf_counter() - t) * 1000; t_rr = 0.0
        if rerank:
            t = time.perf_counter()
            sc = self.rr.score(q, [c["text"] for c in cand])
            order = sorted(range(len(cand)), key=lambda i: -sc[i])
            cand = [{**cand[i], "rerank_score": round(sc[i], 4)} for i in order]
            t_rr = (time.perf_counter() - t) * 1000
        return cand[:k], {"t_dense_ms": t_dense, "t_rerank_ms": t_rr}

    def answer(self, q, rerank=False):
        from app import context as C
        chunks, tm = self.retrieve(q, rerank, C13.K_CTX)
        used, _, st = C.merge_context(chunks, [], C13.MAX_CONTEXT_TOKENS, 0.4)
        msgs = C.build_messages(q, used, [])
        t = time.perf_counter(); raw, n_in, n_out = self.llm.chat(msgs); t_llm = (time.perf_counter() - t) * 1000
        obj = C.parse_json(raw); ans = (obj or {}).get("answer") or raw.strip()[:1000]
        cits = C.check_citations(obj, used, [])
        return {"answer": ans, "json_ok": obj is not None, "refused": C.is_refusal(ans), "citations": cits,
                "context_ids": [c["id"] for c in used], "tokens_in": n_in, "tokens_out": n_out,
                "t_dense_ms": tm["t_dense_ms"], "t_rerank_ms": tm["t_rerank_ms"], "t_llm_ms": t_llm}
