# ЛР14. Розгортання та моніторинг дрейфу (Сагайда Надія, ФЕІм-14с)

## Запуск однією командою
    cp .env.example .env          # задайте NEO4J_PASSWORD
    docker compose up --build     # API на http://localhost:8000, /docs, /metrics, /health
    docker compose --profile monitoring up   # + Prometheus на http://localhost:9090
Граф за замовчуванням локальний (GRAPH_BACKEND=local). Щоб використати Neo4j із контейнера:
    docker compose run --rm api python graph_data/lab9_neo4j.py --uri bolt://neo4j:7687 --user neo4j --password "$NEO4J_PASSWORD" --reset
    потім у .env: GRAPH_BACKEND=neo4j, docker compose up -d api
Секрети лише у .env (він у .gitignore та .dockerignore); у образ і в архів вони не потрапляють.

## Без Docker
    pip install -r requirements.txt pytest scipy matplotlib
    python -m pytest tests            # 51 тест
    GRAPH_BACKEND=local EMBED_BACKEND=hash LLM_BACKEND=stub LOG_FILE=rag_api.log python -m uvicorn app.main:app_factory --factory
    python monitoring/load_test.py --log rag_api.log        # 50 запитів і підсумок
    python monitoring/simulate_drift.py                      # PSI/KS, графіки у reports/
    python monitoring/scenarios.py                           # тривоги, сценарії, хибні тривоги
    python monitoring/evidently_report.py                    # додатковий HTML-звіт (pip install evidently)

## Версії та випадковість
Python 3.11 (образ) / 3.13 (перевірка), версії бібліотек зафіксовано в requirements.txt, seed = 42 (monitoring/synth.py).
Дані дрейфу — синтетична симуляція, а не реальний трафік. Затримки в load_test отримано із заглушками LLM/ембедингів, а не з реальною моделлю.

## Декларація ШІ
Код, конфігурації та звіт підготовлено за допомогою ШІ-асистента Claude (Anthropic); перевірку на своєму комп’ютері виконує студентка.
