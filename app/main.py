# -*- coding: utf-8 -*-
"""REST API (FastAPI): POST /ask, GET /health, GET /sources/{id}, + веб-інтерфейс на GET /."""
import asyncio, os, re, time, uuid
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .errors import ApiError, LLMTimeout, NotFound, TooBusy, Unauthorized, VectorUnavailable
from .logging_setup import get_logger
from .schemas import AskRequest, AskResponse, ErrorBody
from .service import Deps, answer_question
from . import context as C
from . import metrics as M

HERE = os.path.dirname(os.path.abspath(__file__))
_RID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

ERR = {401: {"model": ErrorBody}, 404: {"model": ErrorBody}, 422: {"model": ErrorBody}, 429: {"model": ErrorBody},
       502: {"model": ErrorBody}, 503: {"model": ErrorBody}, 504: {"model": ErrorBody}}


def create_app(settings: Settings = None, deps: Deps = None) -> FastAPI:
    s = settings or Settings.from_env()
    log = get_logger(s.log_file)
    state = {"deps": deps, "inflight": 0, "init_error": None}

    @asynccontextmanager
    async def lifespan(app):
        if state["deps"] is None and os.getenv("WARM_START", "1") == "1":     # завантажуємо індекс/моделі при старті
            try:
                await asyncio.get_running_loop().run_in_executor(None, get_deps)
            except Exception:
                pass                                                         # /health покаже 503, а не впаде процес
        yield

    app = FastAPI(title="medimg GraphRAG API", version="1.0", lifespan=lifespan,
                  description="RAG + граф знань (Neo4j) + векторний пошук (FAISS) + LLM. ЛР 12.")

    def get_deps() -> Deps:
        if state["deps"] is None:                      # ліниве створення: /health відповідає, навіть якщо щось не піднялось
            try:
                state["deps"] = Deps.build(s)
            except ApiError as e:
                state["init_error"] = e; raise
            except Exception as e:
                state["init_error"] = e; raise VectorUnavailable("Сервіс ініціалізується з помилкою") from e
        return state["deps"]

    def check_key(x_api_key: str = Header(default="")):
        if s.api_key and x_api_key != s.api_key:
            raise Unauthorized("Потрібен правильний заголовок X-API-Key")

    def err_json(status, code, message, rid):
        return JSONResponse(status_code=status, content={"code": code, "message": message, "request_id": rid})

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        rid = rid if _RID.match(rid) else uuid.uuid4().hex[:16]
        request.state.rid = rid; t0 = time.time()
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        M.observe_http(request, resp.status_code, time.time() - t0)
        if request.url.path not in ("/", "/openapi.json"):
            log.info("http", extra=dict(event="http", request_id=rid, method=request.method, path=request.url.path,
                                        status=resp.status_code, duration_ms=int((time.time() - t0) * 1000)))
        return resp

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        log.warning("error", extra=dict(event="error", request_id=request.state.rid, status=e.status, error=e.code))
        return err_json(e.status, e.code, e.message, request.state.rid)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, e: RequestValidationError):
        # повідомляємо, ЯКЕ поле не пройшло перевірку, але не повертаємо й не логуємо значення (там може бути текст користувача)
        fields = sorted({".".join(str(x) for x in err["loc"][1:]) or "body" for err in e.errors()})
        log.info("validation", extra=dict(event="validation_failed", request_id=request.state.rid, status=422))
        return err_json(422, "validation_error", "Некоректні вхідні дані у полях: " + ", ".join(fields), request.state.rid)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, e: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(e.status_code, "http_error")
        return err_json(e.status_code, code, "Ресурс не знайдено" if e.status_code == 404 else str(e.detail), request.state.rid)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, e: Exception):
        log.error("error", extra=dict(event="error", request_id=request.state.rid, status=500, error=type(e).__name__))
        return err_json(500, "internal_error", "Внутрішня помилка сервера", request.state.rid)

    # ------------------------------------------------------------------ ендпоінти
    @app.post("/ask", response_model=AskResponse, responses=ERR, dependencies=[Depends(check_key)],
              summary="Поставити питання (GraphRAG)")
    async def ask(req: AskRequest, request: Request):
        rid = request.state.rid
        d = get_deps()
        if state["inflight"] >= s.max_inflight:
            raise TooBusy("Забагато одночасних запитів, спробуйте пізніше")
        state["inflight"] += 1
        suspicious = C.looks_like_injection(req.question)
        try:
            loop = asyncio.get_running_loop()
            try:
                res = await asyncio.wait_for(loop.run_in_executor(None, answer_question, d, req, rid), timeout=s.llm_timeout_s)
            except asyncio.TimeoutError:
                raise LLMTimeout("Час очікування відповіді вичерпано")
        finally:
            state["inflight"] -= 1
        st = res.pop("_stats"); u = res["usage"]
        log.info("ask", extra=dict(event="ask", request_id=rid, status=200, duration_ms=u["duration_ms"],
                                   tokens_in=u["tokens_in"], tokens_out=u["tokens_out"], mode=res["mode"],
                                   n_chunks=st["chunks_used"], n_triples=len(res["graph"]["edges"]),
                                   n_entities=len(res["graph"]["entities"]), refused=res["refused"],
                                   q_len=len(req.question), suspicious=suspicious, degraded=res["graph"]["degraded"],
                                   t_vector_ms=u["t_vector_ms"], t_graph_ms=u["t_graph_ms"], t_llm_ms=u["t_llm_ms"],
                                   model_version=s.model_version, prompt_version=s.prompt_version,
                                   guardrail=res.get("guardrail"), needs_human=res.get("needs_human", False),
                                   llm_calls=st.get("llm_calls", 1), repairs=st.get("repairs", 0), retrieval_mode=s.retrieval_mode))
        M.observe_ask(res, s.model_version, s.prompt_version, st, suspicious)
        return AskResponse(request_id=rid, **res)

    @app.get("/health", summary="Стан сервісу")
    async def health():
        comp, ok = {}, True
        try:
            d = get_deps()
            comp["vector"] = {"status": "ok", "chunks": d.vector.index.ntotal, "backend": d.vector.backend}
            comp["llm"] = {"status": "ok", "backend": d.llm.name}
            if d.graph is None: comp["graph"] = {"status": "off"}
            else:
                try:
                    loop = asyncio.get_running_loop()
                    await asyncio.wait_for(loop.run_in_executor(None, d.graph.ping), timeout=s.neo4j_timeout_s + 1)
                    comp["graph"] = {"status": "ok", "backend": getattr(getattr(d.graph, "backend", None), "name", "graph")}
                except Exception:
                    comp["graph"] = {"status": "down", "backend": getattr(getattr(d.graph, "backend", None), "name", "graph")}
        except ApiError:
            ok = False; comp["vector"] = {"status": "down"}
        overall = "down" if not ok else ("degraded" if comp.get("graph", {}).get("status") == "down" else "ok")
        return JSONResponse(status_code=200 if ok else 503, content={"status": overall, "components": comp})

    @app.get("/sources/{source_id}", responses=ERR, dependencies=[Depends(check_key)], summary="Фрагмент за ідентифікатором")
    async def sources(source_id: str):
        if not re.fullmatch(r"D\d{2}-S\d{2}", source_id):
            raise NotFound("Невідомий ідентифікатор джерела")
        c = get_deps().vector.get(source_id)
        if not c: raise NotFound("Джерело не знайдено")
        return {k: c[k] for k in ("id", "doc", "title", "section", "page", "lang", "text")}

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return M.render()

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(os.path.join(HERE, "static", "index.html"))

    return app


def app_factory():            # uvicorn app.main:app_factory --factory
    return create_app()
