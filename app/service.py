# -*- coding: utf-8 -*-
"""Оркестрація одного запиту: vector_context + graph_context -> злиття -> LLM -> перевірка цитат."""
import json, os, time
from .config import Settings
from .errors import GraphUnavailable, VectorUnavailable
from . import context as C
from .graph_store import GraphService, LocalGraph, Neo4jGraph, display
from .vector_store import VectorStore
from .llm import make_llm
from . import retrieval as R
from . import guardrails as GR


class Deps:
    def __init__(self, settings, vector, graph, llm, reranker=None):
        self.settings, self.vector, self.graph, self.llm, self.reranker = settings, vector, graph, llm, reranker

    @classmethod
    def build(cls, s: Settings):
        vector = VectorStore(s.data_dir, s)
        aliases = {}
        ap = os.path.join(s.data_dir, "aliases.json")
        if os.path.exists(ap): aliases = json.load(open(ap, encoding="utf-8"))
        if s.graph_backend == "off": graph = None
        elif s.graph_backend == "local": graph = GraphService(LocalGraph(s.data_dir), aliases)
        else: graph = GraphService(Neo4jGraph(s.neo4j_uri, s.neo4j_user, s.neo4j_password, s.neo4j_timeout_s), aliases)
        rr = None
        if s.retrieval_mode in ("rerank", "decomp_rerank"):          # реранкер потрібен лише в цих режимах (ЛР15)
            from .reranker import make_reranker
            rr = make_reranker(s)
        return cls(s, vector, graph, make_llm(s), rr)


def vector_context(deps, q, k):
    s = deps.settings
    return R.retrieve(deps.vector, q, k, s.retrieval_mode, deps.reranker, s.rerank_candidates)[0]


def graph_context(deps, q, depth):
    return deps.graph.graph_context(q, depth, deps.settings.max_entities)


def answer_question(deps: Deps, req, request_id):
    """Синхронна частина (виконується в пулі потоків). Повертає dict для AskResponse + службові лічильники."""
    s = deps.settings; warnings = []; t0 = time.time()
    # 1) вектор
    t = time.time(); chunks = vector_context(deps, req.question, req.k); t_vec = (time.time() - t) * 1000
    # 2) граф (за потреби); недоступний граф -> 503 (graph_required) або деградація до чистого RAG
    gc, degraded, t_g = {"entities": [], "edges": [], "nodes": {}, "attrs": []}, False, 0.0
    use_graph = req.use_graph and deps.graph is not None
    if use_graph:
        t = time.time()
        try:
            gc = graph_context(deps, req.question, min(req.depth, s.graph_depth))
        except GraphUnavailable:
            if s.graph_required: raise
            degraded = True; warnings.append("Граф знань недоступний — відповідь лише на основі векторного пошуку")
        t_g = (time.time() - t) * 1000
    facts = C.graph_facts(gc)
    used_c, used_f, stats = C.merge_context(chunks, facts, s.max_context_tokens, s.graph_share)
    messages = C.build_messages(req.question, used_c, used_f, s.prompt_version)
    # 3) LLM (+ перевірка відповіді й одне виправлення, ЛР15)
    import re
    t = time.time(); raw, n_in, n_out = deps.llm.chat(messages); t_llm = (time.time() - t) * 1000; calls = 1; repairs = 0
    obj = C.parse_json(raw); ans = (obj or {}).get("answer") or raw.strip()[:1000]
    cits = C.check_citations(obj, used_c, used_f)
    if s.verify_output:
        c_ids, f_ids = {c["id"] for c in used_c}, {f["id"] for f in used_f}
        issues = GR.validate_output(obj, cits, c_ids, f_ids, ans)
        while issues and calls < GR.MAX_LLM_CALLS:
            msgs2 = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": GR.repair_message(issues)}]
            t = time.time(); raw, a, b = deps.llm.chat(msgs2); t_llm += (time.time() - t) * 1000; n_in += a; n_out += b; calls += 1; repairs += 1
            obj = C.parse_json(raw); ans = (obj or {}).get("answer") or raw.strip()[:1000]
            cits = C.check_citations(obj, used_c, used_f)
            issues = GR.validate_output(obj, cits, c_ids, f_ids, ans)
        if repairs: warnings.append("Відповідь виправлено після перевірки цитат")
        if issues:                                   # навіть після виправлення цитати не підтверджені -> безпечна відмова
            cits = [c for c in cits if c["status"] in ("exact", "fuzzy", "graph")]
            if not cits and not C.is_refusal(ans):
                ans = GR.REFUSAL_TEXT; warnings.append("Відповідь не підтверджена цитатами; замінено на відмову")
    if obj is None: warnings.append("Модель повернула не-JSON; показано сирий текст, цитати не перевірено")
    cited = {c["id"] for c in cits}
    # якщо відповідь містить посилання [Gn]/[Dn-Sn] поза списком citations — теж вважаємо цитованими
    cited |= set(re.findall(r"\[((?:D\d+-S\d+)|(?:G\d+))\]", ans))
    used_fact_ids = {f["id"] for f in used_f}
    sources = [{**{k: c[k] for k in ("id", "doc", "title", "section", "page", "lang", "score", "text")}, "cited": c["id"] in cited}
               for c in used_c]
    nodes = gc["nodes"]; ent = set(gc["entities"]); shown_edges, n_ids = [], set()
    for f in used_f:
        if f["kind"] == "edge":
            shown_edges.append({"id": f["id"], "src": f["src"], "rel": f["rel"], "dst": f["dst"], "depth": f["depth"]})
            n_ids |= {f["src"], f["dst"]}
    n_ids |= ent
    gnodes = [{"id": i, "label": display(nodes[i]) if i in nodes else "", "cls": nodes[i].get("cls") if i in nodes else None,
               "is_entity": i in ent} for i in sorted(n_ids)]
    mode = "rag_degraded" if degraded else ("graphrag" if use_graph else "rag")
    return {
        "answer": ans, "refused": C.is_refusal(ans), "mode": mode, "citations": cits, "sources": sources,
        "graph": {"entities": gc["entities"], "nodes": gnodes, "edges": shown_edges,
                  "facts": [f"[{f['id']}] {f['text']}" for f in used_f], "used": bool(used_f), "degraded": degraded},
        "usage": {"tokens_in": n_in, "tokens_out": n_out, "duration_ms": int((time.time() - t0) * 1000),
                  "t_vector_ms": int(t_vec), "t_graph_ms": int(t_g), "t_llm_ms": int(t_llm)},
        "warnings": warnings, "_stats": {**stats, "llm_calls": calls, "repairs": repairs},
    }
