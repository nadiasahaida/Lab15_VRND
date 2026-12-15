# -*- coding: utf-8 -*-
"""Покращення 1 (ЛР15). Режими пошуку:
 dense — як у ЛР12; rerank — конфігурація B із ЛР13;
 bilingual_rrf — питання + його англійський переклад, списки зливаються за RRF;
 bilingual_rerank — кандидати з обох запитів, реранкер оцінює їх за ОРИГІНАЛЬНИМ питанням;
 decomp_rrf / decomp_rerank — розбиття складного питання на підпитання (експеримент ЛР15: гіпотезу спростовано, у релізі не використовується)."""
import re

_INT = r"(?:як\w*|що|чи|чому|де|коли|чим|скільки|кому|кого|навіщо|how|what|which|why|when|where|who)"
SPLIT = re.compile(rf"\s*,?\s+(?:і|й|та|а також|а|and)\s+(?={_INT}\b)", re.I)
RRF_K = 60


def decompose(q, max_parts=3, min_words=3):
    """Ділить питання лише там, де сполучник веде до нового питального слова. Інакше повертає [q]."""
    parts = [p.strip(" ,;?.!") for p in SPLIT.split(q.strip())]
    parts = [p for p in parts if p]
    if len(parts) < 2 or any(len(p.split()) < min_words for p in parts) or len(parts) > max_parts:
        return [q.strip()]
    return [p + "?" for p in parts]


def rrf(lists, k=RRF_K):
    """lists — списки словників {id,...} у порядку релевантності. Повертає злитий список з полем score = Σ 1/(k+rank)."""
    sc, keep = {}, {}
    for lst in lists:
        for r, c in enumerate(lst, 1):
            sc[c["id"]] = sc.get(c["id"], 0.0) + 1.0 / (k + r); keep.setdefault(c["id"], c)
    return [{**keep[i], "score": round(s, 5)} for i, s in sorted(sc.items(), key=lambda x: -x[1])]


def _tag(cand):
    """Зберігає косинусну схожість векторного пошуку в полі dense_score (потрібна для оцінки впевненості, ЛР15)."""
    return [{**c, "dense_score": c.get("dense_score", c["score"])} for c in cand]


def _rerank(rr, q, cand):
    cand = _tag(cand)
    sc = rr.score(q, [c["text"] for c in cand])
    order = sorted(range(len(cand)), key=lambda i: -sc[i])
    return [{**cand[i], "score": round(sc[i], 4)} for i in order]


def retrieve(vs, q, k=4, mode="dense", rr=None, n_cand=20, tr=None):
    """Повертає (фрагменти, інформація про підпитання)."""
    if mode == "dense":
        return _tag(vs.vector_context(q, k)), [q]
    if mode == "rerank":
        return _rerank(rr, q, vs.vector_context(q, n_cand))[:k], [q]
    if mode in ("bilingual_rrf", "bilingual_rerank"):
        from .translate import is_ukrainian
        en = tr(q) if (tr is not None and is_ukrainian(q)) else None
        if not en or en.strip().lower() == q.strip().lower():       # англомовне питання: окремий переклад не потрібен
            return (_rerank(rr, q, vs.vector_context(q, n_cand))[:k] if mode == "bilingual_rerank" else _tag(vs.vector_context(q, k))), [q]
        a, b = _tag(vs.vector_context(q, n_cand)), _tag(vs.vector_context(en, n_cand))
        if mode == "bilingual_rrf":
            return rrf([a, b])[:k], [q, en]
        seen, cand = set(), []
        for c in a + b:                                             # об'єднання без дублів
            if c["id"] not in seen: seen.add(c["id"]); cand.append(c)
        return _rerank(rr, q, cand)[:k], [q, en]
    subs = decompose(q); queries = [q] + subs if len(subs) > 1 else [q]
    lists = []
    for qq in queries:
        cand = _tag(vs.vector_context(qq, n_cand))
        lists.append(_rerank(rr, qq, cand) if mode == "decomp_rerank" else cand)
    return (rrf(lists)[:k] if len(lists) > 1 else lists[0][:k]), queries
