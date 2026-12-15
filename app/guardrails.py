# -*- coding: utf-8 -*-
"""ЛР15 / Покращення 2: перевірка відповіді моделі (схема JSON, id у контексті, дослівні цитати) і одне виправлення."""
import re

MAX_LLM_CALLS = 2                                     # 1 генерація + не більше 1 виправлення
REFUSAL_TEXT = "Недостатньо даних"


def validate_output(obj, cits, chunk_ids, fact_ids, ans):
    """G4: повертає список проблем (порожній — відповідь прийнята). cits — результат context.check_citations."""
    issues = []
    if not isinstance(obj, dict): return ["not_json"]
    if not isinstance(obj.get("answer"), str) or not obj["answer"].strip(): issues.append("empty_answer")
    if not isinstance(obj.get("citations", []), list): issues.append("bad_citations_type")
    refused = REFUSAL_TEXT.lower() in str(obj.get("answer", "")).lower()
    if not refused and not cits: issues.append("no_citations")
    for c in cits:
        if c["status"] in ("unknown_id", "fail"): issues.append(f"bad_citation:{c['id']}:{c['status']}")
    for m in re.findall(r"\[((?:D\d+-S\d+)|(?:G\d+))\]", ans or ""):
        if m not in chunk_ids and m not in fact_ids: issues.append(f"unknown_ref:{m}")
    return issues


def repair_message(issues):
    return ("Попередня відповідь не пройшла перевірку (" + "; ".join(issues[:4]) + "). Поверни ЛИШЕ JSON за форматом. "
            "Цитуй дослівно з наданих фрагментів і використовуй лише id із контексту. Якщо підтвердження немає — {\"answer\": \"Недостатньо даних\", \"citations\": []}.")
