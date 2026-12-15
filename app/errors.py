# -*- coding: utf-8 -*-
class ApiError(Exception):
    status = 500; code = "internal_error"
    def __init__(self, message="Внутрішня помилка сервера"):
        super().__init__(message); self.message = message

class VectorUnavailable(ApiError):
    status = 503; code = "vector_store_unavailable"
class GraphUnavailable(ApiError):
    status = 503; code = "graph_unavailable"
class LLMTimeout(ApiError):
    status = 504; code = "llm_timeout"
class LLMError(ApiError):
    status = 502; code = "llm_error"
class NotFound(ApiError):
    status = 404; code = "not_found"
class TooBusy(ApiError):
    status = 429; code = "too_many_requests"
class Unauthorized(ApiError):
    status = 401; code = "unauthorized"
