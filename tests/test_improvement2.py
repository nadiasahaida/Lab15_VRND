# -*- coding: utf-8 -*-
import json
from conftest import make_settings
from app.service import Deps, answer_question
from app.schemas import AskRequest
from app import context as C


class SeqLLM:
    """Повертає відповіді по черзі й записує повідомлення (щоб перевірити, що було виправлення)."""
    name = "seq"
    def __init__(self, *outs): self.outs, self.calls = list(outs), []
    def chat(self, messages):
        self.calls.append(messages); o = self.outs[min(len(self.calls) - 1, len(self.outs) - 1)]
        return (o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)), 100, 10


def _deps(llm, **kw):
    base = Deps.build(make_settings(graph_backend="off"))
    s = make_settings(graph_backend="off", **kw)
    return Deps(s, base.vector, None, llm)


Q = AskRequest(question="Яке значення в одиницях Гаунсфілда має вода?", use_graph=False)
GOOD = {"answer": "Вода має 0 HU [D01-S02]", "citations": [{"id": "D01-S02", "quote": "Вода має значення 0 HU"}]}
BAD = {"answer": "Вода має 5 HU [D01-S02]", "citations": [{"id": "D99-S99", "quote": "вигадка"}]}


def test_p2_prompt_differs_and_p1_unchanged():
    assert C.PROMPTS["p1"] == C.SYSTEM_PROMPT and C.PROMPTS["p2"] != C.SYSTEM_PROMPT
    assert "Для іншої частини питання даних недостатньо" in C.PROMPTS["p2"]
    m = C.build_messages("q", [], [], "p2"); assert m[0]["content"] == C.PROMPTS["p2"]
    assert C.build_messages("q", [], [])[0]["content"] == C.SYSTEM_PROMPT


def test_partial_answer_is_not_counted_as_refusal():
    assert not C.is_refusal("Вода має 0 HU [D01-S02]. Для іншої частини питання даних недостатньо.")


def test_verify_off_does_single_call_like_baseline():
    llm = SeqLLM(BAD); r = answer_question(_deps(llm, verify_output=False), Q, "r1")
    assert len(llm.calls) == 1 and r["_stats"]["repairs"] == 0


def test_bad_citation_triggers_exactly_one_repair_and_good_answer_accepted():
    llm = SeqLLM(BAD, GOOD); r = answer_question(_deps(llm, verify_output=True), Q, "r2")
    assert len(llm.calls) == 2 and r["_stats"]["repairs"] == 1 and "0 HU" in r["answer"] and not r["refused"]
    assert "Попередня відповідь не пройшла перевірку" in llm.calls[1][-1]["content"]
    assert any("виправлено" in w for w in r["warnings"])


def test_step_limit_two_calls_max_then_safe_refusal():
    llm = SeqLLM(BAD, BAD, BAD); r = answer_question(_deps(llm, verify_output=True), Q, "r3")
    assert len(llm.calls) == 2                                    # ліміт кроків
    assert r["refused"] and r["answer"] == "Недостатньо даних" and r["citations"] == []


def test_valid_answer_needs_no_repair_and_non_json_is_repaired():
    llm = SeqLLM(GOOD); r = answer_question(_deps(llm, verify_output=True), Q, "r4"); assert len(llm.calls) == 1
    llm = SeqLLM("це не json", GOOD); r = answer_question(_deps(llm, verify_output=True), Q, "r5")
    assert len(llm.calls) == 2 and "0 HU" in r["answer"]
