# -*- coding: utf-8 -*-
"""Cross-encoder реранкер (ЛР15). Завантажується ліниво; у тестах використовується лексична заглушка."""
import threading


class StubReranker:
    def score(self, q, texts):
        from .vector_store import words
        qw = set(words(q))
        return [len(qw & set(words(t))) / (1 + len(qw)) for t in texts]


class CEReranker:
    def __init__(self, model_id):
        import torch
        from sentence_transformers import CrossEncoder
        kw = {"max_length": 512}
        if torch.cuda.is_available(): kw["device"] = "cuda"
        self.m = CrossEncoder(model_id, **kw); self.lock = threading.Lock()
    def score(self, q, texts):
        with self.lock:
            return [float(x) for x in self.m.predict([(q, t) for t in texts], show_progress_bar=False, batch_size=16)]


def make_reranker(s):
    return StubReranker() if s.rerank_backend == "stub" else CEReranker(s.rerank_model)
