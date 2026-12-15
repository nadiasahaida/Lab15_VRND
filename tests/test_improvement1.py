# -*- coding: utf-8 -*-
import json
from app.retrieval import decompose, rrf, retrieve


def test_decompose_splits_only_before_question_word():
    d = decompose("Чому дані слід розбивати за пацієнтами і як це враховують у k-кратній крос-валідації?")
    assert len(d) == 2 and d[1].startswith("як це враховують")
    assert decompose("Які регуляторні вимоги стосуються дрейфу даних і оновлення версій моделі?") == ["Які регуляторні вимоги стосуються дрейфу даних і оновлення версій моделі?"]
    assert len(decompose("Which remedies help with class imbalance and which metrics should replace accuracy?")) == 2
    assert decompose("Що таке DICOM?") == ["Що таке DICOM?"]


def test_decompose_ignores_too_short_parts():
    assert len(decompose("Що це і як?")) == 1


def test_rrf_prefers_items_found_in_several_lists():
    a = [{"id": "A"}, {"id": "B"}, {"id": "C"}]; b = [{"id": "C"}, {"id": "B"}, {"id": "D"}]
    ids = [c["id"] for c in rrf([a, b])]
    assert ids[0] in ("B", "C") and set(ids) == {"A", "B", "C", "D"} and ids.index("A") > ids.index("B")


def test_retrieve_modes_return_k_unique_chunks():
    from conftest import make_settings
    settings_hash = make_settings()
    from app.vector_store import VectorStore
    from app.reranker import StubReranker
    vs = VectorStore(settings_hash.data_dir, settings_hash); rr = StubReranker()
    q = "Як зберігають дані пацієнтів і що таке анонімізація?"
    for mode in ("dense", "rerank", "decomp_rrf", "decomp_rerank"):
        got, qs = retrieve(vs, q, 4, mode, rr)
        ids = [c["id"] for c in got]
        assert len(ids) == 4 and len(set(ids)) == 4, mode
    assert len(retrieve(vs, q, 4, "decomp_rrf", rr)[1]) == 3        # питання + 2 підпитання


def test_holdout_has_valid_chunks():
    ids = {json.loads(l)["id"] for l in open("data/chunks_struct.jsonl", encoding="utf-8")}
    for l in open("golden/golden_v1_1_holdout.jsonl", encoding="utf-8"):
        g = json.loads(l)
        assert set(g["relevant_chunks"]) <= ids and g["version"] == "v1.1-holdout"


def test_bilingual_modes_add_translated_candidates():
    from conftest import make_settings
    from app.vector_store import VectorStore
    from app.reranker import StubReranker
    from app.translate import StubTranslator, is_ukrainian
    s = make_settings(); vs = VectorStore(s.data_dir, s); rr, tr = StubReranker(), StubTranslator()
    assert is_ukrainian("Як Grad-CAM будує теплову карту?") and not is_ukrainian("How does Grad-CAM build a heat map?")
    for mode in ("bilingual_rrf", "bilingual_rerank"):
        got, qs = retrieve(vs, "Як федеративне навчання захищає приватність?", 4, mode, rr, 20, tr)
        assert len(got) == 4 and len({c["id"] for c in got}) == 4 and len(qs) == 2 and "federated" in qs[1]
    got, qs = retrieve(vs, "How does federated learning protect privacy?", 4, "bilingual_rrf", rr, 20, tr)
    assert len(qs) == 1                                          # англомовне питання не перекладається
