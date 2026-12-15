import json, os
import pytest
from app.graph_store import EntityLinker, LocalGraph, GraphService, Neo4jGraph
from app.errors import GraphUnavailable
from app.config import ROOT

DATA = os.path.join(ROOT, "data")
ALIASES = json.load(open(os.path.join(DATA, "aliases.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def gs():
    return GraphService(LocalGraph(DATA), ALIASES)


def test_entity_linking(gs):
    assert gs.linker.link("Яка метрика в моделі CNN v1?") == ["Model_CNN_v1"]
    assert "Dataset_ChestXray14" in gs.linker.link("Скільки знімків у ChestX-ray14?")
    assert gs.linker.link("Що відомо про пацієнта 002?") == ["Patient_002"]
    assert gs.linker.link("Яка модель зробила прогноз для знімка Image_002?") == ["Image_002"]     # не всі Image_*
    assert gs.linker.link("Хто встановив діагноз 001?") == ["Diagnosis_001"]
    assert gs.linker.link("Які знімки захищає Анонімізація DICOM?") == ["Anonymization_1"]       # довший збіг витісняє «DICOM»
    assert gs.linker.link("Яка столиця Франції?") == []


def test_depth_at_most_two_and_no_schema_edges(gs):
    for d in (1, 2):
        gc = gs.graph_context("Розкажи про модель CNN v1", depth=d)
        assert gc["edges"] and max(e["depth"] for e in gc["edges"]) <= d
        assert not {e["rel"] for e in gc["edges"]} & {"INSTANCE_OF", "SUBCLASS_OF"}


def test_depth1_edges_touch_seed_and_depth2_adds_more(gs):
    g1 = gs.graph_context("модель CNN v1", depth=1); g2 = gs.graph_context("модель CNN v1", depth=2)
    assert all("Model_CNN_v1" in (e["src"], e["dst"]) for e in g1["edges"])
    assert len(g2["edges"]) > len(g1["edges"])
    assert any(e["rel"] == "USES_METRIC" and e["depth"] == 2 for e in g2["edges"])      # Model ←OF_MODEL− Eval −USES_METRIC→ Metric


def test_multi_hop_metric_name_needs_depth2(gs):
    g1 = gs.graph_context("модель CNN v1", depth=1); g2 = gs.graph_context("модель CNN v1", depth=2)
    assert not any(e["rel"] == "USES_METRIC" for e in g1["edges"])          # назва метрики (Metric_AUC) на відстані 2
    assert any(e["rel"] == "USES_METRIC" and e["dst"] == "Metric_AUC" for e in g2["edges"])
    assert "0.94" in json.dumps(g2["attrs"])


def test_neo4j_cypher_is_parameterised_and_bounded(monkeypatch):
    calls = []
    g = Neo4jGraph.__new__(Neo4jGraph)
    def fake(q, **p):
        calls.append((q, p))
        if "UNWIND" in q: return [{"src": "A", "rel": "R", "dst": "B", "depth": 1}]
        return [{"id": "A", "cls": "C", "props": {}}, {"id": "B", "cls": "C", "props": {}}]
    g._run = fake
    trip, nodes = g.expand(["A'; MATCH (n) DETACH DELETE n //"], 2)
    q, p = calls[0]
    assert "$id" in q and "DETACH" not in q and p["skip"] == ["INSTANCE_OF", "SUBCLASS_OF"] and "*1..2" in q
    assert trip == {("A", "R", "B"): 1} and set(nodes) == {"A", "B"}
    with pytest.raises(AssertionError):
        g.expand(["A"], 3)


def test_neo4j_unreachable_raises_graph_unavailable():
    g = Neo4jGraph("bolt://127.0.0.1:1", "neo4j", "x", timeout_s=1.0)
    with pytest.raises(GraphUnavailable):
        g.ping()


def test_neo4j_not_configured():
    with pytest.raises(GraphUnavailable):
        Neo4jGraph("", "neo4j", "")
