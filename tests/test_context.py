import json
from app import context as C
from app.service import Deps
from conftest import RecordingLLM, make_settings

Q_MULTI = "Якою метрикою і з яким значенням оцінено модель CNN v1?"


def test_dedup_chunks():
    a = {"id": "D01-S01", "text": "Один і той самий текст"}
    b = {"id": "D01-S01", "text": "інший"}                     # той самий id
    c = {"id": "D02-S01", "text": "один  і ТОЙ самий   текст"}  # той самий текст (з точністю до пробілів/регістру)
    assert [x["id"] for x in C.dedup_chunks([a, b, c])] == ["D01-S01"]


def test_token_limit_applies_and_keeps_first_chunk():
    chunks = [{"id": f"D01-S0{i}", "text": "слово " * 300} for i in range(1, 6)]      # різні id, але однаковий текст -> dedup
    chunks = [dict(c, text=c["text"] + str(i)) for i, c in enumerate(chunks)]
    facts = [{"id": "x", "text": "факт " * 50, "depth": 1, "kind": "edge"} for _ in range(30)]
    uc, uf, st = C.merge_context(chunks, facts, max_tokens=800, graph_share=0.4)
    assert len(uc) >= 1 and st["approx_tokens"] <= 800 + 120 and len(uf) < 30


def test_prompt_has_both_sections_and_ids():
    msgs = C.build_messages("питання?", [{"id": "D07-S01", "title": "T", "section": "S", "text": "txt"}],
                            [{"id": "G1", "text": "A —R→ B"}])
    u = msgs[-1]["content"]
    assert u.index("Фрагменти:") < u.index("Зв'язки графа:") < u.index("Питання:")
    assert "[D07-S01]" in u and "[G1] A —R→ B" in u and "ДАНІ" in msgs[0]["content"]


def test_graph_changes_the_answer(base_deps, mk_client):
    """Багатокрокове питання: значення метрики є лише в графі (Model → Eval → Metric)."""
    rec = RecordingLLM(); d = Deps(make_settings(), base_deps.vector, base_deps.graph, rec)
    c = mk_client(deps=d)
    with_g = c.post("/ask", json={"question": Q_MULTI, "use_graph": True}).json()
    no_g = c.post("/ask", json={"question": Q_MULTI, "use_graph": False}).json()
    assert "0.94" in with_g["answer"] and with_g["mode"] == "graphrag"
    assert any("USES_METRIC" in f for f in with_g["graph"]["facts"]) and any("metricValue=0.94" in f for f in with_g["graph"]["facts"])
    assert no_g["refused"] and no_g["mode"] == "rag" and no_g["graph"]["facts"] == []
    assert "Зв'язки графа:\n(порожньо)" in rec.prompts[1]


def test_vector_source_also_influences(base_deps):
    """Обидва джерела впливають: без фрагментів контекст містив би тільки граф і навпаки."""
    d = base_deps
    ch = d.vector.vector_context("Що таке формат DICOM?", 3); gc = d.graph.graph_context("формат DICOM", 2)
    assert ch and gc["edges"]


def test_check_citations_statuses():
    chunks = [{"id": "D07-S01", "text": "DICOM — стандарт зберігання медичних зображень."}]
    facts = [{"id": "G1", "text": "x"}]
    obj = {"citations": [{"id": "D07-S01", "quote": "стандарт зберігання медичних зображень"},
                         {"id": "D07-S01", "quote": "зовсім вигадана цитата про щось інше"},
                         {"id": "D99-S01", "quote": "q"}, {"id": "G1", "quote": ""}]}
    assert [x["status"] for x in C.check_citations(obj, chunks, facts)] == ["exact", "fail", "unknown_id", "graph"]


def test_parse_json_tolerates_wrapping():
    assert C.parse_json('текст {"answer": "a", "citations": []} кінець')["answer"] == "a"
    assert C.parse_json("не json") is None
