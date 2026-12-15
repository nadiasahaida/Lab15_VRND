# -*- coding: utf-8 -*-
"""Усі параметри оцінювання в одному місці (версії, seed, ціни — ПРИПУЩЕННЯ, їх можна змінити)."""
import os, random
SEED = 42
GOLDEN_VERSION = "v1.0"
K_EVAL = 5                  # глибина для recall@k / MRR
K_CTX = 4                   # скільки фрагментів іде в промпт (як у API ЛР 12)
RERANK_CANDIDATES = 20      # скільки кандидатів з векторного пошуку віддаємо реранкеру
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "ce")      # ce (cross-encoder) | stub (лексичний, тільки тести)
MAX_CONTEXT_TOKENS = 1500
# ---- ПРИПУЩЕННЯ для оцінки вартості (не фактичні тарифи; змінюються тут) ----
PRICE_IN_PER_1M = 0.15      # $ за 1 млн вхідних токенів (умовна ціна API малої моделі)
PRICE_OUT_PER_1M = 0.60     # $ за 1 млн вихідних токенів
GPU_PRICE_PER_HOUR = 0.40   # $ за годину GPU T4 при самостійному хостингу (умовно)
REQUESTS_PER_MONTH = 30000  # 1000 запитів/день
ANSWERABLE = ("simple", "multi")
def seed_all():
    random.seed(SEED)
    try:
        import numpy as np; np.random.seed(SEED)
    except Exception: pass
    try:
        import torch; torch.manual_seed(SEED)
    except Exception: pass
