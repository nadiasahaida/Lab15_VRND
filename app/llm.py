# -*- coding: utf-8 -*-
"""LLM-бекенди: hf (Qwen у процесі), openai (OpenAI-сумісний HTTP), stub (детермінована заглушка для тестів)."""
import json, re, threading, time
from .errors import LLMError, LLMTimeout
from .vector_store import words


class StubLLM:
    """Детермінована заглушка (НЕ мовна модель): відповідає першим реченням блоку контексту, що найбільше
    перетинається з питанням за основами слів; якщо перетин малий — відмова. Лише для тестів/офлайн-демо."""
    name = "stub"
    STOP = {"що", "яка", "який", "яке", "які", "таке", "для", "або", "this", "what", "is", "the", "of", "and"}
    def chat(self, messages):
        user = messages[-1]["content"]
        qm = re.search(r"Питання:(.*)$", user, re.S); q = qm.group(1) if qm else ""
        qw = {w for w in words(q) if len(w) >= 4 and w not in self.STOP}
        blocks = re.findall(r"^\[(D\d+-S\d+|G\d+)\] (.*?)(?=^\[(?:D\d+-S\d+|G\d+)\]|\n\nЗв'язки графа:|\n\nПитання:|\Z)", user, re.S | re.M)
        scored = []
        for bid, body in blocks:
            bw = set(words(body)); sc = len(qw & bw)
            if sc >= 2: scored.append((sc, bid, body.strip()))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            out = {"answer": "Недостатньо даних", "citations": []}
        else:
            top = scored[:2]; cits, parts = [], []
            for _, bid, body in top:
                body1 = re.sub(r"^(#+ .*|\(документ:.*)\n?", "", body.strip(), flags=re.M) if bid.startswith("D") else body
                sent = re.split(r"(?<=[.!?])\s", body1.strip())[0]
                parts.append(f"{sent} [{bid}]")
                if bid.startswith("D"): cits.append({"id": bid, "quote": " ".join(sent.split()[:20])})
            out = {"answer": " ".join(parts), "citations": cits}
        raw = json.dumps(out, ensure_ascii=False)
        return raw, len(user) // 3, len(raw) // 3


class HFLLM:
    name = "hf"
    def __init__(self, model_id, max_new_tokens=320):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16 if torch.cuda.is_available() else torch.bfloat16, low_cpu_mem_usage=True,
            device_map="auto" if torch.cuda.is_available() else None)
        self.model.eval(); self.max_new = max_new_tokens; self.lock = threading.Lock()
    def chat(self, messages):
        try:
            with self.lock:
                text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
                with self.torch.no_grad():
                    out = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=False,
                                              pad_token_id=self.tok.eos_token_id)
            new = out[0][ids.shape[1]:]
            return self.tok.decode(new, skip_special_tokens=True), int(ids.shape[1]), int(len(new))
        except Exception as e:
            import traceback; traceback.print_exc()          # причина — у server_stdout.log (без тексту питання)
            raise LLMError("Помилка генерації відповіді") from e


class OpenAICompatLLM:
    name = "openai"
    def __init__(self, base_url, api_key, model, timeout_s, max_new_tokens=320):
        self.url = base_url.rstrip("/") + "/chat/completions"; self.key = api_key; self.model = model
        self.timeout = timeout_s; self.max_new = max_new_tokens
    def chat(self, messages):
        import httpx
        try:
            r = httpx.post(self.url, timeout=self.timeout, headers={"Authorization": f"Bearer {self.key}"},
                           json={"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_new})
            r.raise_for_status(); j = r.json()
            return j["choices"][0]["message"]["content"], j["usage"]["prompt_tokens"], j["usage"]["completion_tokens"]
        except httpx.TimeoutException as e:
            raise LLMTimeout("LLM не відповіла вчасно") from e
        except Exception as e:
            raise LLMError("Помилка виклику LLM") from e


def make_llm(s):
    if s.llm_backend == "stub": return StubLLM()
    if s.llm_backend == "openai": return OpenAICompatLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_timeout_s, s.llm_max_new_tokens)
    return HFLLM(s.llm_model, s.llm_max_new_tokens)
