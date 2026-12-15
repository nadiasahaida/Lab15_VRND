# -*- coding: utf-8 -*-
"""Граф знань: зв'язування сутностей із запиту + розширення сусідами (глибина ≤ 2).
graph_context(q) — Результат 2, крок 2. Два бекенди з однаковим результатом: Neo4j і локальний (graph.json)."""
import json, os, re
from .errors import GraphUnavailable
from .vector_store import stem

SKIP_RELS = ["INSTANCE_OF", "SUBCLASS_OF"]       # «схемні» ребра не розширюємо — вони роздувають контекст


def _norm_tokens(s):
    return [stem(w) for w in re.findall(r"[^\W_]+", s.lower())]


def _surface_forms(node, aliases):
    p = node["props"]; forms = set()
    for key in ("label_uk", "label_en", "modelName", "datasetName", "patientId", "imageId"):
        if isinstance(p.get(key), str): forms.add(p[key])
    forms.add(node["id"].replace("_", " "))
    for f in list(forms):                         # «Пневмонія (пацієнт 002)» -> також «Пневмонія»
        base = re.sub(r"\s*\(.*?\)", "", f).strip()
        if base: forms.add(base)
    forms.update(aliases.get(node["id"], []))
    return [t for t in (tuple(_norm_tokens(f)) for f in forms) if t and sum(len(x) for x in t) >= 3]


class EntityLinker:
    """Словникове зв'язування: слова запиту (після стемінгу) порівнюються з назвами вузлів-індивідів.
    Беремо найдовший збіг; вкладені в нього коротші збіги відкидаємо."""
    def __init__(self, nodes, aliases=None):
        self.nodes = {n["id"]: n for n in nodes}
        self.forms = []
        for n in nodes:
            for t in _surface_forms(n, aliases or {}):
                self.forms.append((t, n["id"]))

    def link(self, q, max_entities=4):
        qt = _norm_tokens(q); found = {}
        for t, nid in self.forms:
            L = len(t)
            for i in range(0, len(qt) - L + 1):
                if tuple(qt[i:i + L]) == t:
                    prev = found.get(nid)
                    if not prev or L > prev[1] - prev[0]:
                        found[nid] = (i, i + L)
        ids = sorted(found, key=lambda n: (-(found[n][1] - found[n][0]), found[n][0]))
        keep = []
        for n in ids:                             # відкидаємо збіги, що повністю лежать у довшому
            a, b = found[n]
            if any(found[m][0] <= a and b <= found[m][1] and (found[m][1] - found[m][0]) > (b - a) for m in keep):
                continue
            keep.append(n)
        keep.sort(key=lambda n: found[n][0])
        return keep[:max_entities]


def display(node):
    p = node["props"]
    return p.get("label_uk") or p.get("modelName") or p.get("datasetName") or p.get("patientId") or ""


def _expand_from_edges(seed_ids, edges_by_node, depth):
    """Ребра, що лежать на шляхах довжиною ≤ depth від зерна (без INSTANCE_OF/SUBCLASS_OF), з мінімальною глибиною."""
    res = {}
    for s in seed_ids:
        lvl1 = edges_by_node.get(s, [])
        for e in lvl1:
            res[(e["src"], e["rel"], e["dst"])] = min(res.get((e["src"], e["rel"], e["dst"]), 9), 1)
        if depth >= 2:
            nb = {e["dst"] if e["src"] == s else e["src"] for e in lvl1}
            for n in nb:
                for e in edges_by_node.get(n, []):
                    k = (e["src"], e["rel"], e["dst"])
                    res[k] = min(res.get(k, 9), 2)
    return res


class LocalGraph:
    """Той самий граф з data/graph.json (експорт із ЛР 9) — для тестів/офлайн-запуску."""
    name = "local"
    def __init__(self, data_dir):
        g = json.load(open(os.path.join(data_dir, "graph.json"), encoding="utf-8"))
        self.nodes = {n["id"]: n for n in g["nodes"]}
        self.edges_by_node = {}
        for e in g["edges"]:
            self.edges_by_node.setdefault(e["src"], []).append(e)
            self.edges_by_node.setdefault(e["dst"], []).append(e)
    def ping(self): return True
    def catalog(self): return list(self.nodes.values())
    def expand(self, seed_ids, depth):
        trip = _expand_from_edges(seed_ids, self.edges_by_node, depth)
        ids = {x for k in trip for x in (k[0], k[2])} | set(seed_ids)
        return trip, {i: self.nodes[i] for i in ids if i in self.nodes}


class Neo4jGraph:
    name = "neo4j"
    def __init__(self, uri, user, password, timeout_s=5.0):
        if not uri or not password:
            raise GraphUnavailable("Не задано NEO4J_URI / NEO4J_PASSWORD")
        from neo4j import GraphDatabase, Query
        self.timeout = timeout_s
        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=timeout_s,
                                           max_connection_lifetime=300)
    def _run(self, q, **p):
        from neo4j import Query
        try:
            with self.driver.session(default_access_mode="READ") as s:
                return [r.data() for r in s.run(Query(q, timeout=self.timeout), **p)]   # таймаут транзакції на стороні сервера
        except Exception as e:                          # будь-яка помилка драйвера/БД -> зрозумілий 503
            raise GraphUnavailable("Neo4j недоступний") from e
    def ping(self):
        return self._run("RETURN 1 AS ok")[0]["ok"] == 1
    def catalog(self):
        rows = self._run("MATCH (n:Individual) OPTIONAL MATCH (n)-[:INSTANCE_OF]->(c:Class) "
                         "RETURN n.id AS id, c.id AS cls, n{.*} AS props")
        return [{"id": r["id"], "cls": r["cls"], "props": r["props"]} for r in rows]
    def expand(self, seed_ids, depth):
        depth = int(depth)
        assert depth in (1, 2)                      # межі шляху не параметризуються в Cypher, тому перевіряємо
        trip = {}
        q = (f"MATCH p=(s:Individual {{id:$id}})-[*1..{depth}]-() "
             "WHERE all(r IN relationships(p) WHERE NOT type(r) IN $skip) "
             "UNWIND range(0, size(relationships(p))-1) AS i "
             "WITH relationships(p)[i] AS r, i+1 AS lvl "
             "RETURN startNode(r).id AS src, type(r) AS rel, endNode(r).id AS dst, min(lvl) AS depth")
        for sid in seed_ids:
            for r in self._run(q, id=sid, skip=SKIP_RELS):
                k = (r["src"], r["rel"], r["dst"]); trip[k] = min(trip.get(k, 9), r["depth"])
        ids = list({x for k in trip for x in (k[0], k[2])} | set(seed_ids))
        rows = self._run("MATCH (n:Individual) WHERE n.id IN $ids OPTIONAL MATCH (n)-[:INSTANCE_OF]->(c:Class) "
                         "RETURN n.id AS id, c.id AS cls, n{.*} AS props", ids=ids)
        return trip, {r["id"]: {"id": r["id"], "cls": r["cls"], "props": r["props"]} for r in rows}


class GraphService:
    """graph_context(q): сутності -> розширення -> впорядковані «факти» з ідентифікаторами G1, G2…"""
    def __init__(self, backend, aliases=None):
        self.backend = backend; self.aliases = aliases or {}; self._linker = None
    @property
    def linker(self):
        if self._linker is None:
            self._linker = EntityLinker(self.backend.catalog(), self.aliases)
        return self._linker
    def ping(self): return self.backend.ping()

    def graph_context(self, q, depth=2, max_entities=4):
        seeds = self.linker.link(q, max_entities)
        if not seeds:
            return {"entities": [], "edges": [], "nodes": {}, "attrs": []}
        trip, nodes = self.backend.expand(seeds, depth)
        # пріоритет: глибина 1, потім 2; усередині — за ребрами, що торкаються сутностей запиту
        order = sorted(trip.items(), key=lambda kv: (kv[1], 0 if (kv[0][0] in seeds or kv[0][2] in seeds) else 1, kv[0]))
        edges = [{"src": k[0], "rel": k[1], "dst": k[2], "depth": d} for k, d in order]
        skip = {"label_uk", "label_en"}
        attrs = []
        for nid in seeds + [e["dst"] for e in edges] + [e["src"] for e in edges]:
            n = nodes.get(nid)
            if not n or any(a["node"] == nid for a in attrs): continue
            pr = {k: v for k, v in n["props"].items() if k not in skip}
            if pr: attrs.append({"node": nid, "props": pr})
        return {"entities": seeds, "edges": edges, "nodes": nodes, "attrs": attrs}
