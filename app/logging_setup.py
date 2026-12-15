# -*- coding: utf-8 -*-
"""Структуроване (JSON) журналювання. У журнал потрапляють лише технічні поля —
тексту питання, відповіді, IP-адрес і ключів там немає (див. розділ «Ризики» звіту)."""
import json, logging, sys, time

ALLOWED = ("event", "request_id", "method", "path", "status", "duration_ms", "tokens_in", "tokens_out", "mode",
           "n_chunks", "n_triples", "n_entities", "refused", "q_len", "suspicious", "error", "degraded",
           "t_vector_ms", "t_graph_ms", "t_llm_ms", "model_version", "prompt_version",
           "guardrail", "needs_human", "llm_calls", "repairs", "retrieval_mode")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        o = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z", "level": record.levelname}
        for k in ALLOWED:                      # біла лістка полів: решта з extra ігнорується
            if hasattr(record, k):
                o[k] = getattr(record, k)
        if not hasattr(record, "event"):
            o["msg"] = record.getMessage()
        return json.dumps(o, ensure_ascii=False)


def get_logger(log_file=""):
    lg = logging.getLogger("rag")
    if not lg.handlers:
        lg.setLevel(logging.INFO); lg.propagate = False
        h = logging.StreamHandler(sys.stdout); h.setFormatter(JsonFormatter()); lg.addHandler(h)
        if log_file:
            fh = logging.FileHandler(log_file, encoding="utf-8"); fh.setFormatter(JsonFormatter()); lg.addHandler(fh)
    return lg
