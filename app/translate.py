# -*- coding: utf-8 -*-
"""ЛР15 / Покращення 1: переклад україномовного питання англійською (Helsinki-NLP/opus-mt-uk-en, ~300 МБ, ≈0.4 с на CPU)
для двомовного пошуку: корпус містить англомовні документи (D19–D24), а e5-small гірше зіставляє укр. питання з англ. текстом."""
import re


def is_ukrainian(q):
    letters = [ch for ch in q if ch.isalpha()]
    return bool(letters) and sum("а" <= ch.lower() <= "я" or ch.lower() in "іїєґ" for ch in letters) / len(letters) > 0.5


class StubTranslator:
    """Лише для тестів: словникова підміна кількох слів."""
    D = {"градієнти": "gradients", "карту": "map", "федеративне": "federated", "навчання": "learning"}
    def __call__(self, q): return " ".join(self.D.get(w.lower().strip("?,."), w) for w in q.split())


class MarianTranslator:
    def __init__(self, model_id="Helsinki-NLP/opus-mt-uk-en"):
        import threading
        from transformers import MarianMTModel, MarianTokenizer
        self.tok = MarianTokenizer.from_pretrained(model_id); self.m = MarianMTModel.from_pretrained(model_id).eval(); self.lock = threading.Lock()
        self.cache = {}
    def __call__(self, q):
        if q in self.cache: return self.cache[q]
        import torch
        with self.lock, torch.no_grad():
            b = self.tok([q], return_tensors="pt", padding=True, truncation=True, max_length=128)
            out = self.m.generate(**b, num_beams=2, max_new_tokens=64)
        self.cache[q] = self.tok.decode(out[0], skip_special_tokens=True); return self.cache[q]


def make_translator(s):
    return StubTranslator() if s.translate_backend == "stub" else MarianTranslator(s.translate_model)
