# -*- coding: utf-8 -*-
"""Векторний пошук (FAISS) над фрагментами з ЛР 11. vector_context(q) — Результат 2, крок 1."""
import json, os, re, zlib
import numpy as np
from .errors import VectorUnavailable


def stem(w):
    return w[:5] if len(w) > 5 else w            # та сама проста «стемінгізація», що й у ЛР 11


def words(s):
    return [stem(w) for w in re.findall(r"[\w'’]+", s.lower())]


class HashEmbedder:
    """Детермінований «мішок слів» (хешування основ слів у 512-вимірний вектор).
    Потрібен для тестів і запуску без моделі; якість нижча за e5, але FAISS-частина та сама."""
    dim = 512
    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in words(text):
            v[zlib.crc32(w.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v
    def passages(self, texts): return np.stack([self._vec(t) for t in texts]).astype("float32")
    def queries(self, texts): return self.passages(texts)


class E5Embedder:
    def __init__(self, model_id, device=None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model_id, device=device); self.m.max_seq_length = 512
        self.dim = self.m.get_sentence_embedding_dimension()
    def passages(self, texts):
        return self.m.encode(["passage: " + t for t in texts], normalize_embeddings=True, show_progress_bar=False).astype("float32")
    def queries(self, texts):
        return self.m.encode(["query: " + t for t in texts], normalize_embeddings=True, show_progress_bar=False).astype("float32")


class VectorStore:
    def __init__(self, data_dir, settings):
        import faiss
        path = os.path.join(data_dir, "chunks_struct.jsonl")
        if not os.path.exists(path):
            raise VectorUnavailable("Немає файлу з фрагментами")
        self.chunks = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.by_id = {c["id"]: c for c in self.chunks}
        if settings.embed_backend == "hash":
            self.emb = HashEmbedder()
            self.index = faiss.IndexFlatIP(self.emb.dim)
            self.index.add(self.emb.passages([c["text"] for c in self.chunks]))
        else:
            self.emb = E5Embedder(settings.emb_model)
            idx = os.path.join(data_dir, "faiss_struct.index")
            if not os.path.exists(idx):
                raise VectorUnavailable("Немає файлу індексу FAISS")
            self.index = faiss.read_index(idx)
        if self.index.ntotal != len(self.chunks):
            raise VectorUnavailable("Індекс і фрагменти не збігаються за кількістю")
        self.backend = settings.embed_backend

    def vector_context(self, q, k=4):
        """top-k фрагментів із метаданими: [{id, doc, title, section, page, lang, score, text}]"""
        try:
            D, I = self.index.search(self.emb.queries([q]), k)
        except Exception as e:                   # збій індексу/моделі -> зрозумілий 503
            raise VectorUnavailable("Помилка векторного пошуку") from e
        out = []
        for s, i in zip(D[0], I[0]):
            if i < 0: continue
            c = self.chunks[int(i)]
            out.append({**{k2: c[k2] for k2 in ("id", "doc", "title", "section", "page", "lang", "text")}, "score": round(float(s), 4)})
        return out

    def get(self, cid):
        return self.by_id.get(cid)
