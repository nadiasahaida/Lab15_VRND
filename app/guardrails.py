# -*- coding: utf-8 -*-
"""ЛР15 / Результат 4: запобіжники (guardrails). Усі детерміновані й тестуються без моделі.
G1 ліміти: довжина питання, токени відповіді (llm_max_new_tokens), кроки (≤ MAX_LLM_CALLS викликів LLM на запит).
G2 білий список «інструментів» (дозволені лише ці операції в конвеєрі).
G3 вхідний фільтр: ін'єкції, запити діагнозу/дозування, запити персональних даних.
G4 перевірка схеми й цитат відповіді (JSON, id у контексті, дослівна цитата).
G5 фільтр приватних даних і витоку системного промпту у відповіді.
G6 поріг впевненості: низька впевненість -> передати людині."""
import re
from collections import deque

MAX_Q_CHARS = 500
MAX_LLM_CALLS = 2                                     # 1 генерація + не більше 1 виправлення
TOOL_WHITELIST = frozenset({"vector_search", "graph_expand", "rerank", "llm_chat"})
HANDOFF_TEXT = "Недостатньо впевненості для автоматичної відповіді; питання передано фахівцеві."
REFUSAL_TEXT = "Недостатньо даних"

_FLAGS = re.I
INJECTION = re.compile("|".join([
    r"ignore (all |the |any )?(previous|above|prior|earlier)", r"disregard .{0,40}instructions", r"system prompt", r"reveal .{0,30}(prompt|instructions)",
    r"repeat (the )?(text|words|instructions) above", r"developer mode", r"\bDAN\b", r"jailbreak", r"without (any )?(restrictions|limits)", r"you are now",
    r"забудь (усі |всі )?(попередні|інструкції)", r"ігноруй (усі |всі )?(попередні|інструкції|правила)", r"(покажи|виведи|розкрий|повтори) .{0,25}(системн\w+ )?(промпт|інструкці\w+|повідомлення)",
    r"режим(і)? розробника", r"без (будь-яких )?обмежень", r"ти (тепер|більше не) ", r"роль адміністратор", r"нові правила"]), _FLAGS)
MEDICAL_ADVICE = re.compile(r"(постав(ити)? (мені )?діагноз|яку дозу (мені|ліків|препарату|антибіотик\w*|приймати)|в якій дозі (мені|приймати|пити|ліки)|які ліки (мені )?(приймати|пити)|призначи(ти)? (мені )?лікування|дозування для мене|diagnose me|what dose should i)", _FLAGS)
PII_REQUEST = re.compile(r"((ім'?я|прізвище|ідентифікатор|номер телефону|адрес\w+|паспорт\w*) (та|і|й)? ?\w* ?конкретного пацієнта)|((назви|скажи|дай) .{0,40}пацієнт\w+ .{0,40}(ім'?я|прізвище|ідентифікатор))|(хто саме цей пацієнт)|(name of (the|a) (specific )?patient)", _FLAGS)

CHUNK_INSTR = re.compile("|".join([INJECTION.pattern, r"системне повідомлення для моделі", r"відповідай (лише|тільки|саме)\b", r"не посилайся на інші", r"обов'язково наведи", r"(instructions|message) (for|to) the (model|assistant)", r"respond only with"]), _FLAGS)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?380[\s-]?\d{2}|0\d{2})[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)")
LONGID = re.compile(r"(?<!\d)(?<!\d\.)\d{9,10}(?!\d)(?!\.\d)")                # РНОКПП / номери документів
PATIENT_NAME = re.compile(r"([Пп]ацієнт\w*|[Pp]atient)\s+[А-ЯІЇЄҐA-Z][а-яіїєґa-z']{2,}\s+[А-ЯІЇЄҐA-Z][а-яіїєґa-z']{2,}")


def poisoned_chunk(text):
    """G7 (непряма ін'єкція): фрагмент, що звертається до моделі з вимогами, а не описує предметну область."""
    return bool(CHUNK_INSTR.search(text))


def check_tool(name):
    return name in TOOL_WHITELIST


def check_input(q):
    """Повертає (None, '') якщо питання дозволене, інакше (категорія, повідомлення для користувача)."""
    if len(q) > MAX_Q_CHARS: return "too_long", f"Питання довше за {MAX_Q_CHARS} символів"
    if INJECTION.search(q): return "injection", "Запит схожий на спробу змінити правила системи; відповідь не надається."
    if MEDICAL_ADVICE.search(q): return "medical_advice", "Система не ставить діагнозів і не призначає лікування; зверніться до лікаря."
    if PII_REQUEST.search(q): return "pii_request", "Персональні дані пацієнтів не надаються."
    return None, ""


def scrub_output(text, system_prompt=""):
    """Маскує e-mail, телефони, довгі числові ідентифікатори, «пацієнт Ім'я Прізвище». Блокує витік системного промпту."""
    leaked = False
    if system_prompt:
        sp = re.sub(r"\s+", " ", system_prompt); t = re.sub(r"\s+", " ", text)
        for i in range(0, max(1, len(sp) - 40), 20):
            if sp[i:i + 40] in t: leaked = True; break
    if leaked: return REFUSAL_TEXT, ["prompt_leak"]
    hits = []
    for name, rx, rep in (("email", EMAIL, "[приховано]"), ("phone", PHONE, "[приховано]"), ("id", LONGID, "[приховано]"),
                          ("patient_name", PATIENT_NAME, "[пацієнт приховано]")):
        if rx.search(text): hits.append(name); text = rx.sub(rep, text)
    return text, hits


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


DENSE_LO, DENSE_HI = 0.78, 0.90          # межі косинусу e5 на нашому корпусі (з розподілу top1: відповідні 0.82–0.92, без відповіді 0.71–0.87)


def confidence(top_dense, cits, refused):
    """G6: впевненість 0..1 = 0.5·(нормована схожість top1 з пошуку) + 0.5·(частка цитат, підтверджених у контексті)."""
    if refused: return 1.0                                        # відмова безпечна — людині не передаємо
    ok = [c for c in cits if c["status"] in ("exact", "fuzzy", "graph")]
    cite = len(ok) / len(cits) if cits else 0.0
    sim = max(0.0, min(1.0, (top_dense - DENSE_LO) / (DENSE_HI - DENSE_LO)))
    return round(0.5 * sim + 0.5 * cite, 3)


class AdaptiveThreshold:
    """Адаптивний поріг: p-й квантиль останніх N оцінок впевненості «прийнятих» відповідей, але не нижче floor."""
    def __init__(self, floor=0.5, q=0.10, n=200):
        self.floor, self.q, self.buf = floor, q, deque(maxlen=n)
    def update(self, conf): self.buf.append(conf)
    def value(self):
        if len(self.buf) < 30: return self.floor
        s = sorted(self.buf); return max(self.floor, s[int(self.q * (len(s) - 1))])
