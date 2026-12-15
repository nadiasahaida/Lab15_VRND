// ЛР 9 — запити Cypher (Neo4j 5). Виконувати по одному.

// ---- Обмеження та індекси
CREATE CONSTRAINT class_id IF NOT EXISTS FOR (n:Class) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT individual_id IF NOT EXISTS FOR (n:Individual) REQUIRE n.id IS UNIQUE;
CREATE INDEX class_label_uk IF NOT EXISTS FOR (n:Class) ON (n.label_uk);
CREATE INDEX individual_label_uk IF NOT EXISTS FOR (n:Individual) ON (n.label_uk);
CREATE INDEX individual_patient IF NOT EXISTS FOR (n:Individual) ON (n.patientId);
SHOW CONSTRAINTS;
SHOW INDEXES;

// ---- Контрольні лічильники
MATCH (n) RETURN labels(n) AS labels, count(*) AS cnt;
MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS cnt ORDER BY cnt DESC;

// ---- Результат 3
// C1. Скільки вузлів кожного виду (клас / індивід) у графі?
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS cnt ORDER BY label;

// C2. Які пацієнти є в базі, їхній вік і стать? (WHERE, ORDER BY)
MATCH (p:Individual)-[:INSTANCE_OF]->(:Class {id:'Patient'}) WHERE p.age >= 18 RETURN p.id AS id, p.age AS age, p.sex AS sex ORDER BY age DESC;

// C3. Яка модель з якою метрикою і яким значенням оцінена? (кілька зв'язків)
MATCH (ev:Individual)-[:OF_MODEL]->(md:Individual), (ev)-[:USES_METRIC]->(mt:Individual) RETURN md.id AS model, mt.id AS metric, ev.metricValue AS value ORDER BY value DESC;

// C4. Які знімки є в кожному обстеженні, якщо обстеження може не мати знімків? (OPTIONAL MATCH + collect)
MATCH (e:Individual)-[:INSTANCE_OF]->(:Class)-[:SUBCLASS_OF*0..]->(:Class {id:'Examination'}) OPTIONAL MATCH (e)-[:PRODUCES]->(im:Individual) RETURN e.id AS exam, collect(im.id) AS images, count(im) AS n ORDER BY exam;

// C5. Яка середня впевненість прогнозів і скільки прогнозів зробила кожна модель? (avg, count)
MATCH (pr:Individual)-[:OUTPUT_OF]->(md:Individual) RETURN md.id AS model, count(pr) AS predictions, round(avg(pr.confidence),3) AS avg_conf ORDER BY model;

// C6. Які прогнози мають впевненість не нижче порога? (параметр $min_conf, ORDER BY + LIMIT)  (параметри: :param {"min_conf": 0.8, "lim": 3})
MATCH (pr:Individual) WHERE pr.confidence >= $min_conf RETURN pr.id AS prediction, pr.confidence AS confidence ORDER BY confidence DESC LIMIT $lim;

// C7. Знімки без анонімізації (NOT-шаблон)
MATCH (im:Individual)-[:INSTANCE_OF]->(:Class {id:'MedicalImage'}) WHERE NOT ((:Individual)-[:PROTECTS]->(im)) RETURN im.id AS image ORDER BY image;

// PROFILE (db hits):
PROFILE MATCH (p:Individual)-[:INSTANCE_OF]->(:Class {id:'Patient'}) WHERE p.age >= 18 RETURN p.id AS id, p.age AS age, p.sex AS sex ORDER BY age DESC;

// ---- Результат 4
// P1_ancestors. Усі предки класу Patient (шлях змінної довжини)
MATCH (:Class {id:'Patient'})-[:SUBCLASS_OF*1..]->(a:Class) RETURN DISTINCT a.id AS ancestor ORDER BY ancestor;

// P1_descendants. Усі нащадки класу Examination
MATCH (d:Class)-[:SUBCLASS_OF*1..]->(:Class {id:'Examination'}) RETURN DISTINCT d.id AS descendant ORDER BY descendant;

// P2_shortest. Найкоротший шлях між Patient_001 і Diagnosis_001 (будь-які ребра)
MATCH (a:Individual {id:'Patient_001'}), (b:Individual {id:'Diagnosis_001'}), p = shortestPath((a)-[*..15]-(b)) RETURN [n IN nodes(p) | n.id] AS path, length(p) AS hops;

// P2_shortest_cls. Найкоротший шлях між класами CTImage і Person (по ієрархії)
MATCH (a:Class {id:'CTImage'}), (b:Class {id:'Person'}), p = shortestPath((a)-[:SUBCLASS_OF*..15]-(b)) RETURN [n IN nodes(p) | n.id] AS path, length(p) AS hops;

// P3_degree. Топ-5 найзв'язаніших вузлів (ступінь = вхідні + вихідні ребра)
MATCH (n) OPTIONAL MATCH (n)-[r]-() RETURN labels(n)[0] AS kind, n.id AS node, count(r) AS degree ORDER BY degree DESC, node LIMIT 5;

// P3_degree_ind. Топ-5 найзв'язаніших індивідів (без ребер INSTANCE_OF)
MATCH (n:Individual) OPTIONAL MATCH (n)-[r]-(:Individual) RETURN n.id AS node, count(r) AS degree ORDER BY degree DESC, node LIMIT 5;

// ---- Підграф для скріншота (Neo4j Browser / Query, режим Graph)
MATCH p = (pt:Individual)-[:UNDERGOES]->(:Individual)-[:PRODUCES]->(:Individual)<-[:PREDICTION_FOR]-(:Individual)-[:SUPPORTS_DIAGNOSIS]->(:Individual) RETURN p;