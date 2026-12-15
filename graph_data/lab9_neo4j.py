# -*- coding: utf-8 -*-
"""
Лабораторна робота 9. Збереження знань у графовій базі даних (Neo4j).
Вхід: онтологія з ЛР 8 у форматі Turtle (medimg_ontology.ttl).
Одним запуском виконуються всі 5 результатів, вивід друкується і зберігається у lab9_results.json.

Запуск (Neo4j Aura Free або Docker):
    pip install rdflib neo4j
    python lab9_neo4j.py --uri neo4j+s://XXXX.databases.neo4j.io --user neo4j --password "<пароль>" --reset
Пароль у файл не записується. Режим без БД (лише розбір онтології і контрольні лічильники):
    python lab9_neo4j.py --dump-only
"""
import argparse, json, re, statistics, sys, time
from collections import defaultdict
import rdflib
from rdflib import RDF, RDFS, OWL, Literal, URIRef

NS = "http://example.org/medimg/ontology.owl#"
SEED = 42  # у роботі немає випадкових операцій; значення зафіксовано для відтворюваності


# ----------------------------------------------------------------------------
# 0. Розбір онтології (джерело правди) і правила відображення
# ----------------------------------------------------------------------------
def local(u):
    return str(u).split("#")[-1]


def snake(name):
    """hasModality -> HAS_MODALITY"""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


def pyval(lit):
    v = lit.toPython()
    if isinstance(v, bool) or isinstance(v, (int, float, str)):
        return v
    if v.__class__.__name__ == "Decimal":
        return float(v)
    return str(v)


def load_ontology(path):
    g = rdflib.Graph()
    g.parse(path, format="turtle")
    classes = {s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef) and str(s).startswith(NS)}
    inds = {s for s in g.subjects(RDF.type, OWL.NamedIndividual)}
    obj_props = {s for s in g.subjects(RDF.type, OWL.ObjectProperty)}
    dat_props = {s for s in g.subjects(RDF.type, OWL.DatatypeProperty)}

    cls_rows = [{"id": "Thing", "label_uk": "Thing", "label_en": "Thing"}]
    for c in sorted(classes, key=str):
        lab = defaultdict(str)
        for l in g.objects(c, RDFS.label):
            lab[l.language or "x"] = str(l)
        cls_rows.append({"id": local(c), "label_uk": lab.get("uk", ""), "label_en": lab.get("en", "")})

    sub_rows = []
    for c, p in g.subject_objects(RDFS.subClassOf):
        if c in classes and isinstance(p, URIRef):
            sub_rows.append({"child": local(c), "parent": "Thing" if p == OWL.Thing else local(p)})

    ind_rows, inst_rows, rel_rows = [], [], []
    for i in sorted(inds, key=str):
        props = {}
        for p, o in g.predicate_objects(i):
            if p in dat_props and isinstance(o, Literal):
                props[local(p)] = pyval(o)
            elif p == RDFS.label:
                props["label_" + (o.language or "x")] = str(o)
        ind_rows.append({"id": local(i), "props": props})
        for t in g.objects(i, RDF.type):
            if t in classes:
                inst_rows.append({"ind": local(i), "cls": local(t)})
        for p, o in g.predicate_objects(i):
            if p in obj_props and o in inds:
                rel_rows.append({"type": snake(local(p)), "from": local(i), "to": local(o)})

    n_attr = sum(len(r["props"]) for r in ind_rows)
    src = {
        "triples": len(g),
        "classes": len(classes), "classes_with_Thing": len(cls_rows),
        "subClassOf": len(sub_rows), "individuals": len(ind_rows),
        "type_links": len(inst_rows), "object_prop_links": len(rel_rows),
        "object_prop_types": len({r["type"] for r in rel_rows}), "datatype_attributes": n_attr,
    }
    return g, dict(classes=cls_rows, sub=sub_rows, inds=ind_rows, inst=inst_rows, rels=rel_rows), src


# ----------------------------------------------------------------------------
# 1-2. Схема, обмеження, ідемпотентний імпорт (MERGE)
# ----------------------------------------------------------------------------
SCHEMA = [
    "CREATE CONSTRAINT class_id IF NOT EXISTS FOR (n:Class) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT individual_id IF NOT EXISTS FOR (n:Individual) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX class_label_uk IF NOT EXISTS FOR (n:Class) ON (n.label_uk)",
    "CREATE INDEX individual_label_uk IF NOT EXISTS FOR (n:Individual) ON (n.label_uk)",
    "CREATE INDEX individual_patient IF NOT EXISTS FOR (n:Individual) ON (n.patientId)",
]


def run(session, q, **p):
    return list(session.run(q, **p))


def do_import(session, data):
    run(session, "UNWIND $rows AS r MERGE (c:Class {id:r.id}) SET c.label_uk=r.label_uk, c.label_en=r.label_en", rows=data["classes"])
    run(session, "UNWIND $rows AS r MATCH (a:Class {id:r.child}),(b:Class {id:r.parent}) MERGE (a)-[:SUBCLASS_OF]->(b)", rows=data["sub"])
    run(session, "UNWIND $rows AS r MERGE (i:Individual {id:r.id}) SET i += r.props", rows=data["inds"])
    run(session, "UNWIND $rows AS r MATCH (i:Individual {id:r.ind}),(c:Class {id:r.cls}) MERGE (i)-[:INSTANCE_OF]->(c)", rows=data["inst"])
    by_type = defaultdict(list)
    for r in data["rels"]:
        by_type[r["type"]].append(r)
    for t, rows in by_type.items():
        assert re.fullmatch(r"[A-Z_]+", t)  # тип ребра не параметризується, тому перевіряємо
        run(session, f"UNWIND $rows AS r MATCH (a:Individual {{id:r.from}}),(b:Individual {{id:r.to}}) MERGE (a)-[:{t}]->(b)", rows=rows)


def counts(session):
    nodes = {tuple(r["l"]): r["c"] for r in run(session, "MATCH (n) RETURN labels(n) AS l, count(*) AS c ORDER BY l")}
    rels = {r["t"]: r["c"] for r in run(session, "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY t")}
    return {"nodes": {",".join(k): v for k, v in nodes.items()},
            "total_nodes": sum(nodes.values()), "total_rels": sum(rels.values()), "rels": rels}


# ----------------------------------------------------------------------------
# 3-4. Запити Cypher
# ----------------------------------------------------------------------------
QUERIES = [
    ("C1", "Скільки вузлів кожного виду (клас / індивід) у графі?",
     "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt ORDER BY label", {}),
    ("C2", "Які пацієнти є в базі, їхній вік і стать? (WHERE, ORDER BY)",
     "MATCH (p:Individual)-[:INSTANCE_OF]->(:Class {id:'Patient'}) WHERE p.age >= 18 "
     "RETURN p.id AS id, p.age AS age, p.sex AS sex ORDER BY age DESC", {}),
    ("C3", "Яка модель з якою метрикою і яким значенням оцінена? (кілька зв'язків)",
     "MATCH (ev:Individual)-[:OF_MODEL]->(md:Individual), (ev)-[:USES_METRIC]->(mt:Individual) "
     "RETURN md.id AS model, mt.id AS metric, ev.metricValue AS value ORDER BY value DESC", {}),
    ("C4", "Які знімки є в кожному обстеженні, якщо обстеження може не мати знімків? (OPTIONAL MATCH + collect)",
     "MATCH (e:Individual)-[:INSTANCE_OF]->(:Class)-[:SUBCLASS_OF*0..]->(:Class {id:'Examination'}) OPTIONAL MATCH (e)-[:PRODUCES]->(im:Individual) "
     "RETURN e.id AS exam, collect(im.id) AS images, count(im) AS n ORDER BY exam", {}),
    ("C5", "Яка середня впевненість прогнозів і скільки прогнозів зробила кожна модель? (avg, count)",
     "MATCH (pr:Individual)-[:OUTPUT_OF]->(md:Individual) "
     "RETURN md.id AS model, count(pr) AS predictions, round(avg(pr.confidence),3) AS avg_conf ORDER BY model", {}),
    ("C6", "Які прогнози мають впевненість не нижче порога? (параметр $min_conf, ORDER BY + LIMIT)",
     "MATCH (pr:Individual) WHERE pr.confidence >= $min_conf "
     "RETURN pr.id AS prediction, pr.confidence AS confidence ORDER BY confidence DESC LIMIT $lim",
     {"min_conf": 0.8, "lim": 3}),
    ("C7", "Знімки без анонімізації (NOT-шаблон)",
     "MATCH (im:Individual)-[:INSTANCE_OF]->(:Class {id:'MedicalImage'}) WHERE NOT ((:Individual)-[:PROTECTS]->(im)) "
     "RETURN im.id AS image ORDER BY image", {}),
]
PROFILE_Q = "C2"

PATH_Q = {
    "P1_ancestors": ("Усі предки класу Patient (шлях змінної довжини)",
        "MATCH (:Class {id:'Patient'})-[:SUBCLASS_OF*1..]->(a:Class) RETURN DISTINCT a.id AS ancestor ORDER BY ancestor", {}),
    "P1_descendants": ("Усі нащадки класу Examination",
        "MATCH (d:Class)-[:SUBCLASS_OF*1..]->(:Class {id:'Examination'}) RETURN DISTINCT d.id AS descendant ORDER BY descendant", {}),
    "P2_shortest": ("Найкоротший шлях між Patient_001 і Diagnosis_001 (будь-які ребра)",
        "MATCH (a:Individual {id:'Patient_001'}), (b:Individual {id:'Diagnosis_001'}), p = shortestPath((a)-[*..15]-(b)) "
        "RETURN [n IN nodes(p) | n.id] AS path, length(p) AS hops", {}),
    "P2_shortest_cls": ("Найкоротший шлях між класами CTImage і Person (по ієрархії)",
        "MATCH (a:Class {id:'CTImage'}), (b:Class {id:'Person'}), p = shortestPath((a)-[:SUBCLASS_OF*..15]-(b)) "
        "RETURN [n IN nodes(p) | n.id] AS path, length(p) AS hops", {}),
    "P3_degree": ("Топ-5 найзв'язаніших вузлів (ступінь = вхідні + вихідні ребра)",
        "MATCH (n) OPTIONAL MATCH (n)-[r]-() RETURN labels(n)[0] AS kind, n.id AS node, count(r) AS degree "
        "ORDER BY degree DESC, node LIMIT 5", {}),
    "P3_degree_ind": ("Топ-5 найзв'язаніших індивідів (без ребер INSTANCE_OF)",
        "MATCH (n:Individual) OPTIONAL MATCH (n)-[r]-(:Individual) RETURN n.id AS node, count(r) AS degree "
        "ORDER BY degree DESC, node LIMIT 5", {}),
}
SUBGRAPH_Q = ("MATCH p = (pt:Individual)-[:UNDERGOES]->(:Individual)-[:PRODUCES]->(:Individual)<-[:PREDICTION_FOR]-(:Individual)"
              "-[:SUPPORTS_DIAGNOSIS]->(:Individual) RETURN p")

# ----------------------------------------------------------------------------
# 5. SPARQL-еквіваленти трьох однакових питань
# ----------------------------------------------------------------------------
PFX = f"PREFIX : <{NS}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\nPREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
CMP = [
    ("S1", "Пацієнти: id, вік, стать",
     PFX + "SELECT ?id ?age ?sex WHERE { ?p a :Patient ; :age ?age ; :sex ?sex . BIND(STRAFTER(STR(?p),'#') AS ?id) } ORDER BY ?id",
     "MATCH (p:Individual)-[:INSTANCE_OF]->(:Class {id:'Patient'}) RETURN p.id AS id, p.age AS age, p.sex AS sex ORDER BY id"),
    ("S2", "Усі предки класу Patient",
     PFX + "SELECT DISTINCT ?a WHERE { :Patient rdfs:subClassOf+ ?x . BIND(STRAFTER(STR(?x),'#') AS ?n) "
           "BIND(IF(?x = owl:Thing,'Thing',?n) AS ?a) } ORDER BY ?a",
     "MATCH (:Class {id:'Patient'})-[:SUBCLASS_OF*1..]->(a:Class) RETURN DISTINCT a.id AS a ORDER BY a"),
    ("S3", "Екземпляри будь-якого підкласу Examination",
     PFX + "SELECT ?i ?c WHERE { ?x a ?k . ?k rdfs:subClassOf* :Examination . ?x a owl:NamedIndividual . "
           "BIND(STRAFTER(STR(?x),'#') AS ?i) BIND(STRAFTER(STR(?k),'#') AS ?c) } ORDER BY ?i",
     "MATCH (i:Individual)-[:INSTANCE_OF]->(c:Class)-[:SUBCLASS_OF*0..]->(:Class {id:'Examination'}) "
     "RETURN i.id AS ind, c.id AS cls ORDER BY ind"),
]


def tuples(rows):
    return [tuple(str(x) for x in r) for r in rows]


def total_dbhits(plan):
    if plan is None:
        return 0
    n = plan.get("args", {}).get("DbHits", plan.get("dbHits", 0)) or 0
    return n + sum(total_dbhits(c) for c in plan.get("children", []))


def timeit(fn, n=20):
    fn()  # прогрів
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return round(statistics.mean(ts), 2), round(statistics.pstdev(ts), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttl", default="medimg_ontology.ttl")
    ap.add_argument("--uri"); ap.add_argument("--user", default="neo4j"); ap.add_argument("--password")
    ap.add_argument("--database", default=None)
    ap.add_argument("--reset", action="store_true", help="спочатку видалити всі вузли (лише для навчальної бази!)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default="lab9_results.json")
    ap.add_argument("--dump-only", action="store_true")
    a = ap.parse_args()

    g, data, src = load_ontology(a.ttl)
    res = {"source_counts": src}
    print("== Джерело (rdflib) ==")
    for k, v in src.items():
        print(f"  {k:22s} {v}")
    if a.dump_only:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=2); return
    if not (a.uri and a.password):
        sys.exit("потрібні --uri і --password (або --dump-only)")

    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(a.uri, auth=(a.user, a.password)); drv.verify_connectivity()
    S = lambda: drv.session(database=a.database) if a.database else drv.session()

    with S() as s:
        # ---- Результат 1
        print("\n== РЕЗУЛЬТАТ 1. Обмеження та індекси ==")
        if a.reset:  # чиста навчальна база: видаляємо дані, обмеження та індекси (крім службових LOOKUP)
            run(s, "MATCH (n) DETACH DELETE n")
            for r in run(s, "SHOW CONSTRAINTS YIELD name"):
                run(s, f"DROP CONSTRAINT `{r['name']}` IF EXISTS")
            for r in run(s, "SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP'"):
                run(s, f"DROP INDEX `{r['name']}` IF EXISTS")
        for q in SCHEMA:
            run(s, q)
        run(s, "CALL db.awaitIndexes()")
        cons = [dict(r) for r in run(s, "SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties")]
        idx = [dict(r) for r in run(s, "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, state WHERE type <> 'LOOKUP'")]
        for c in cons: print("  constraint:", c)
        for i in idx: print("  index:     ", i)
        res["constraints"], res["indexes"] = cons, idx

        # ---- Результат 2
        print("\n== РЕЗУЛЬТАТ 2. Ідемпотентний імпорт ==")
        t = time.perf_counter(); do_import(s, data); t1 = time.perf_counter() - t
        c1 = counts(s)
        t = time.perf_counter(); do_import(s, data); t2 = time.perf_counter() - t
        c2 = counts(s)
        print(f"  запуск 1: вузлів {c1['total_nodes']}, ребер {c1['total_rels']} ({t1:.2f} c)")
        print(f"  запуск 2: вузлів {c2['total_nodes']}, ребер {c2['total_rels']} ({t2:.2f} c)")
        same = (c1["total_nodes"], c1["total_rels"]) == (c2["total_nodes"], c2["total_rels"])
        print("  дублікатів немає:", same)
        exp_nodes = src["classes_with_Thing"] + src["individuals"]
        exp_rels = src["subClassOf"] + src["type_links"] + src["object_prop_links"]
        print(f"  очікувано з джерела: вузлів {exp_nodes}, ребер {exp_rels}  -> збігається: "
              f"{c2['total_nodes']==exp_nodes and c2['total_rels']==exp_rels}")
        print("  MATCH (n) RETURN labels(n), count(*):", c2["nodes"])
        print("  ребра за типами:", c2["rels"])
        res["import"] = {"run1": c1, "run2": c2, "idempotent": same, "expected_nodes": exp_nodes,
                         "expected_rels": exp_rels, "sec1": round(t1, 2), "sec2": round(t2, 2)}

        # ---- Результат 3
        print("\n== РЕЗУЛЬТАТ 3. Запити Cypher ==")
        res["queries"] = {}
        for qid, question, q, p in QUERIES:
            rows = [dict(r) for r in run(s, q, **p)]
            print(f"\n[{qid}] {question}\n  {q}\n  params={p}  рядків: {len(rows)}")
            for r in rows[:6]: print("   ", r)
            res["queries"][qid] = {"question": question, "cypher": q, "params": p, "rows": len(rows), "sample": rows[:6]}
        pq = next(x for x in QUERIES if x[0] == PROFILE_Q)
        summ = s.run("PROFILE " + pq[2], **pq[3]).consume()
        hits = total_dbhits(summ.profile)
        print(f"\n  PROFILE {PROFILE_Q}: сумарно db hits = {hits}")
        res["profile"] = {"query": PROFILE_Q, "db_hits": hits}

        # ---- Результат 4
        print("\n== РЕЗУЛЬТАТ 4. Шляхи та аналіз графа ==")
        res["paths"] = {}
        for k, (title, q, p) in PATH_Q.items():
            rows = [dict(r) for r in run(s, q, **p)]
            print(f"\n[{k}] {title}\n  {q}")
            for r in rows[:30]: print("   ", r)
            res["paths"][k] = {"title": title, "cypher": q, "rows": rows}
        print("\n  Для скріншота підграфа виконайте у Neo4j Browser:\n  ", SUBGRAPH_Q)

        # ---- Результат 5
        print("\n== РЕЗУЛЬТАТ 5. SPARQL vs Cypher ==")
        res["compare"] = []
        for sid, question, sq, cq in CMP:
            rs = tuples(g.query(sq)); rc = tuples([list(r.values()) for r in run(s, cq)])
            equal = rs == rc
            ms_s, sd_s = timeit(lambda: list(g.query(sq)), a.runs)
            ms_c, sd_c = timeit(lambda: list(s.run(cq)), a.runs)
            print(f"  [{sid}] {question}: SPARQL {len(rs)} рядків, Cypher {len(rc)} рядків, збігаються: {equal}; "
                  f"SPARQL {ms_s}±{sd_s} мс, Cypher {ms_c}±{sd_c} мс")
            res["compare"].append({"id": sid, "question": question, "sparql": sq, "cypher": cq, "rows_sparql": len(rs),
                                   "rows_cypher": len(rc), "equal": equal, "ms_sparql": ms_s, "sd_sparql": sd_s,
                                   "ms_cypher": ms_c, "sd_cypher": sd_c})
    drv.close()
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=2, default=str)
    print("\nРезультати збережено у", a.out)


if __name__ == "__main__":
    main()
