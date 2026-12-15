import json
from tests.conftest import LogCapture  # noqa


def test_metrics_endpoint_counts_requests(client):
    client.get("/health")
    client.post("/ask", json={"question": "Що таке DICOM?"})
    client.post("/ask", json={"question": ""})                       # 422
    client.get("/sources/D99-S99")                                   # 404
    t = client.get("/metrics").text
    assert 'http_requests_total{method="POST",path="/ask",status="200"}' in t
    assert 'status="422"' in t and 'status="404"' in t
    assert "http_request_duration_seconds_bucket" in t and "rag_stage_duration_seconds_bucket" in t
    assert 'rag_ask_total{mode=' in t and "rag_tokens_in_total" in t


def test_metrics_have_no_user_text_and_low_cardinality(client):
    client.post("/ask", json={"question": "секретне питання про пацієнта Іваненка"})
    client.get("/sources/D01-S01")
    t = client.get("/metrics").text
    assert "Іваненка" not in t and "пацієнт" not in t
    assert 'path="/sources/{source_id}"' in t and 'D01-S01' not in t


def test_ask_log_has_versions(mk_client, logs):
    c = mk_client(model_version="m-test", prompt_version="p-test")
    assert c.post("/ask", json={"question": "Що таке DICOM?"}).status_code == 200
    ask = [json.loads(l) for l in logs if '"event": "ask"' in l]
    assert ask and ask[0]["model_version"] == "m-test" and ask[0]["prompt_version"] == "p-test"
    assert "request_id" in ask[0] and "duration_ms" in ask[0] and "tokens_in" in ask[0]
