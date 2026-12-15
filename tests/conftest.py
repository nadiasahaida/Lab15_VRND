import json, logging, os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app
from app.service import Deps
from app.errors import GraphUnavailable


def make_settings(**kw):
    # тести виконуються на детермінованих заглушках і на ЯВНІЙ базовій конфігурації (v1-before);
    # значення за замовчуванням версії v2-after перевіряє окремо tests/test_defaults.py
    s = Settings(embed_backend="hash", graph_backend="local", llm_backend="stub", log_file="",
                 retrieval_mode="dense", prompt_version="p1", guardrails=False, verify_output=False, model_version="qwen2.5-3b-v1",
                 translate_backend="stub", rerank_backend="stub")
    for k, v in kw.items(): setattr(s, k, v)
    return s


@pytest.fixture(scope="session")
def base_deps():
    return Deps.build(make_settings())


@pytest.fixture()
def mk_client(base_deps):
    def _mk(deps=None, **kw):
        s = make_settings(**kw)
        d = deps or Deps(s, base_deps.vector, base_deps.graph, base_deps.llm)
        d.settings = s
        return TestClient(create_app(s, d), raise_server_exceptions=False)
    return _mk


@pytest.fixture()
def client(mk_client):
    return mk_client()


class LogCapture(logging.Handler):
    def __init__(self): super().__init__(); self.lines = []
    def emit(self, r):
        from app.logging_setup import JsonFormatter
        self.lines.append(JsonFormatter().format(r))


@pytest.fixture()
def logs():
    h = LogCapture(); lg = logging.getLogger("rag"); lg.addHandler(h)
    yield h.lines
    lg.removeHandler(h)


class RecordingLLM:
    """Записує промпт і відповідає «0.94», лише якщо цей факт був у контексті (перевірка, що граф змінює відповідь)."""
    name = "recording"
    def __init__(self): self.prompts = []
    def chat(self, messages):
        u = messages[-1]["content"]; self.prompts.append(u)
        ans = ("AUC-ROC, значення 0.94 [G12]" if "metricValue=0.94" in u else "Недостатньо даних")
        return json.dumps({"answer": ans, "citations": []}, ensure_ascii=False), 100, 10


class SlowLLM:
    name = "slow"
    def chat(self, messages): time.sleep(1.0); return '{"answer":"x","citations":[]}', 1, 1


class BrokenGraph:
    name = "broken"
    def ping(self): raise GraphUnavailable("down")
    def graph_context(self, *a, **k): raise GraphUnavailable("down")
