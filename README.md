# ЛР15. Оптимізація системи (Сагайда Надія, ФЕІм-14с)

База: GraphRAG API з ЛР12–ЛР14. Версії в git: `v1-before` (до) → `v2-after` (після). Історія: `git log --oneline`.

## Що змінено (кожне — окремий коміт)
1. **Покращення 1 — двомовний пошук** (`app/translate.py`, `app/retrieval.py`): україномовне питання перекладається англійською (Helsinki-NLP/opus-mt-uk-en), кандидати з обох запитів об'єднуються, реранкер bge-reranker-v2-m3 оцінює їх за ОРИГІНАЛЬНИМ питанням. Експеримент «розбиття питання на підпитання» (режими `decomp_*`) гіпотезу спростував і не використовується.
2. **Покращення 2 — промпт p2 і перевірка відповіді** (`app/context.py`, `app/guardrails.py::validate_output`): самоперевірка, часткові відповіді, приклад; схема JSON та цитати перевіряються, при порушенні — одне виправлення (максимум 2 виклики LLM), інакше безпечна відмова.
3. **Запобіжники** (`app/guardrails.py`): G1 ліміти (довжина питання, токени, кроки), G2 білий список інструментів, G3 фільтр вхідних запитів, G4 схема й цитати, G5 фільтр приватних даних і витоку промпту, G6 поріг впевненості → передача людині, G7 відкидання отруєних фрагментів.

## Конфігурація (змінні середовища, див. `app/config.py`)
`RETRIEVAL_MODE` = dense | rerank | bilingual_rrf | bilingual_rerank, `PROMPT_VERSION` = p1 | p2, `VERIFY_OUTPUT`, `GUARDRAILS`, `HANDOFF_THRESHOLD`.
Версія `v1-before`: dense / p1 / вимкнено. Версія `v2-after`: bilingual_rerank / p2 / увімкнено (значення за замовчуванням у `config.py` після тегу).

## Відтворення
    pip install -r requirements.txt pytest            # тести (заглушки, без GPU)
    python -m pytest tests                            # 71 тест
    pip install -r requirements-gpu.txt               # реальні моделі (Colab T4)
    EMBED_BACKEND=e5 LLM_BACKEND=stub python -m lab15.retrieval_eval --out results15        # пошук: A, B, BI, BIR
    EMBED_BACKEND=e5 LLM_BACKEND=hf   python -m lab15.run_compare --out results15 --mode bilingual_rerank
    EMBED_BACKEND=e5 LLM_BACKEND=hf   python -m lab15.judge_compare --out results15       # суддя + compare.tsv
    python -m lab15.summarize --tsv results15/compare.tsv --out reports15                  # підсумки з довірчими інтервалами
    python -m lab15.regression --summary reports15/summary.json                            # ворота релізу (gates.json)
Seed = 42, модель-суддя Qwen2.5-3B-Instruct (temperature 0), прогони на T4. Набори: `golden/golden_v1.jsonl` (36), `golden/golden_v1_1_holdout.jsonl` (24, нові), `golden/security_v1.jsonl` (8 атак).

## Обмеження
- Контрольний набір v1.1 та набір безпеки підготовлено ШІ-асистентом і потребують перевірки студенткою; частина питань (HX01–HX07) навмисно спрямована на слабке місце (укр. питання → англ. документи).
- Суддя — та сама мала модель, що й генератор (див. ЛР13: узгодженість з людиною Спірмена ≈ 0,82).
- Вартість — за умовними цінами `lab13/config13.py`, не реальний рахунок.

## Декларація ШІ
Код, набори даних, звіт підготовлено за допомогою ШІ-асистента Claude (Anthropic) за завданням студентки; прогони виконано в Google Colab. Секрети в архів не входять.
