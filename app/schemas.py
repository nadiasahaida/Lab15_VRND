# -*- coding: utf-8 -*-
import re
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")          # невідомі поля -> 422
    question: str = Field(..., min_length=3, max_length=500, description="Питання користувача (3–500 символів)")
    k: int = Field(4, ge=1, le=10, description="Скільки фрагментів брати з векторного індексу")
    use_graph: bool = Field(True, description="false = чистий RAG (без графа) — для порівняння")
    depth: int = Field(2, ge=1, le=2, description="Глибина розширення в графі (1 або 2)")

    @field_validator("question")
    @classmethod
    def clean(cls, v: str) -> str:
        v = _CTRL.sub(" ", v).strip()                   # керівні символи прибираємо
        if len(v) < 3:
            raise ValueError("питання занадто коротке")
        return v


class Citation(BaseModel):
    id: str
    quote: str = ""
    status: str = Field(..., description="exact | fuzzy | fail | unknown_id | graph")


class Source(BaseModel):
    id: str; doc: str; title: str; section: str; page: int; lang: str; score: float
    cited: bool
    text: str


class GraphNode(BaseModel):
    id: str; label: str = ""; cls: Optional[str] = None; is_entity: bool = False


class GraphEdge(BaseModel):
    id: str; src: str; rel: str; dst: str; depth: int


class GraphInfo(BaseModel):
    entities: List[str] = []
    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []
    facts: List[str] = []                               # рядки «Зв'язки графа», що потрапили в промпт
    used: bool = False
    degraded: bool = False


class Usage(BaseModel):
    tokens_in: int; tokens_out: int; duration_ms: int
    t_vector_ms: int; t_graph_ms: int; t_llm_ms: int


class AskResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    mode: str                                           # graphrag | rag | rag_degraded
    citations: List[Citation]
    sources: List[Source]
    graph: GraphInfo
    usage: Usage
    warnings: List[str] = []
    needs_human: bool = False                           # ЛР15: низька впевненість -> передати фахівцеві
    guardrail: Optional[str] = None                     # ЛР15: injection | medical_advice | pii_request | prompt_leak | private_data | low_confidence
    confidence: Optional[float] = None


class ErrorBody(BaseModel):
    code: str; message: str; request_id: str
