# -*- coding: utf-8 -*-
"""Налаштування — лише зі змінних середовища (секрети в коді та в репозиторії не зберігаються)."""
import os
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _b(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # --- бекенди: реальні або заглушки (для тестів і запуску без GPU/інтернету) ---
    embed_backend: str = "e5"          # e5 | hash
    graph_backend: str = "neo4j"       # neo4j | local | off
    llm_backend: str = "hf"            # hf | openai | stub
    # --- Neo4j (секрети тільки зі змінних середовища) ---
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_timeout_s: float = 5.0
    graph_required: bool = False       # True: недоступний граф -> 503; False: відповідаємо лише з векторів (degraded)
    # --- LLM ---
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    llm_base_url: str = ""             # для llm_backend=openai (OpenAI-сумісний endpoint)
    llm_api_key: str = ""
    llm_timeout_s: float = 60.0
    llm_max_new_tokens: int = 320
    emb_model: str = "intfloat/multilingual-e5-small"
    # --- контекст і межі ---
    top_k: int = 4
    retrieval_mode: str = "bilingual_rerank"      # dense | rerank | bilingual_rrf | bilingual_rerank | decomp_* (ЛР15)
    translate_backend: str = "marian"  # marian | stub
    translate_model: str = "Helsinki-NLP/opus-mt-uk-en"
    rerank_backend: str = "ce"         # ce | stub
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = 20
    graph_depth: int = 2               # глибина розширення в графі (≤ 2)
    max_entities: int = 4
    max_context_tokens: int = 1500     # бюджет контексту (фрагменти + зв'язки)
    graph_share: float = 0.4           # мінімальна частка бюджету, що резервується під граф
    max_question_len: int = 500
    max_inflight: int = 4              # одночасних запитів /ask; решта -> 429
    api_key: str = ""                  # якщо задано — потрібен заголовок X-API-Key
    log_file: str = ""
    model_version: str = "qwen2.5-3b-v2"      # версії для журналу та метрик (відстеження змін)
    prompt_version: str = "p2"            # p1 — базовий промпт ЛР12, p2 — ЛР15 (самоперевірка, часткові відповіді, приклад)
    guardrails: bool = True               # ЛР15: вхідний фільтр, фільтр приватних даних/витоку, передача людині
    handoff_threshold: float = 0.6        # нижча впевненість -> needs_human
    verify_output: bool = False           # ЛР15: перевірка схеми/цитат відповіді + одне виправлення
    data_dir: str = os.path.join(ROOT, "data")

    @classmethod
    def from_env(cls):
        d = cls()
        for f in d.__dataclass_fields__:
            v = os.getenv(f.upper())
            if v is None or v == "":
                continue
            cur = getattr(d, f)
            setattr(d, f, _b(f.upper(), cur) if isinstance(cur, bool) else type(cur)(v))
        if d.graph_depth > 2 or d.graph_depth < 1:
            raise ValueError("GRAPH_DEPTH має бути 1 або 2")
        return d
