# -*- coding: utf-8 -*-
"""Метрики Prometheus: лічильники та гістограми запитів. Мітки лише з малим набором значень
(шлях із шаблону, статус, режим, версії) — без тексту питань і request_id (інакше «вибух» кардинальності та витік даних)."""
from fastapi import Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()
HTTP_REQ = Counter("http_requests_total", "HTTP-запити", ["method", "path", "status"], registry=REGISTRY)
HTTP_LAT = Histogram("http_request_duration_seconds", "Тривалість HTTP-запиту, с", ["path"], registry=REGISTRY,
                     buckets=(.01, .05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60))
ASK = Counter("rag_ask_total", "Запити /ask за режимом і версіями", ["mode", "model_version", "prompt_version", "refused"], registry=REGISTRY)
TOK_IN = Counter("rag_tokens_in_total", "Вхідні токени", ["model_version"], registry=REGISTRY)
TOK_OUT = Counter("rag_tokens_out_total", "Вихідні токени", ["model_version"], registry=REGISTRY)
SUSP = Counter("rag_suspicious_total", "Запити, схожі на ін’єкцію", registry=REGISTRY)
STAGE = Histogram("rag_stage_duration_seconds", "Тривалість етапів", ["stage"], registry=REGISTRY,
                  buckets=(.005, .01, .05, .1, .25, .5, 1, 2.5, 5, 10, 30))


GUARD = Counter("rag_guardrail_total", "Спрацювання запобіжників", ["kind"], registry=REGISTRY)
REPAIR = Counter("rag_repairs_total", "Виправлення відповіді після перевірки цитат", registry=REGISTRY)
HANDOFF = Counter("rag_handoff_total", "Передано людині (низька впевненість)", registry=REGISTRY)


def _path(request: Request) -> str:
    r = request.scope.get("route")
    return getattr(r, "path", "unmatched")          # шаблон /sources/{source_id}, а не конкретний id


def observe_http(request: Request, status: int, seconds: float):
    p = _path(request)
    if p == "/metrics":
        return
    HTTP_REQ.labels(request.method, p, str(status)).inc(); HTTP_LAT.labels(p).observe(seconds)


def observe_ask(res: dict, model_v: str, prompt_v: str, stats: dict, suspicious: bool):
    u = res["usage"]
    ASK.labels(res["mode"], model_v, prompt_v, str(bool(res["refused"])).lower()).inc()
    TOK_IN.labels(model_v).inc(u["tokens_in"]); TOK_OUT.labels(model_v).inc(u["tokens_out"])
    for st, k in (("vector", "t_vector_ms"), ("graph", "t_graph_ms"), ("llm", "t_llm_ms")):
        STAGE.labels(st).observe(u[k] / 1000)
    if suspicious:
        SUSP.inc()
    if res.get("guardrail"): GUARD.labels(res["guardrail"]).inc()
    if res.get("needs_human"): HANDOFF.inc()
    if stats.get("repairs"): REPAIR.inc(stats["repairs"])


def render() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
