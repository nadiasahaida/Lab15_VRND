"""Конфігурація за замовчуванням = версія v2-after (ЛР15); базова v1-before задається явно (див. conftest)."""
from app.config import Settings


def test_defaults_are_the_after_configuration():
    s = Settings()
    assert s.retrieval_mode == "bilingual_rerank"
    assert s.prompt_version == "p2"
    assert s.guardrails is True
    assert s.verify_output is False          # verify+repair відкинуто за результатами порівняння (див. звіт, V2)
    assert s.handoff_threshold == 0.6
    assert s.model_version == "qwen2.5-3b-v2"


def test_before_configuration_is_reproducible_by_overrides():
    s = Settings(retrieval_mode="dense", prompt_version="p1", guardrails=False, verify_output=False)
    assert (s.retrieval_mode, s.prompt_version, s.guardrails) == ("dense", "p1", False)
