"""
One error envelope for the whole API:

    {"error": {"code": "VALIDATION_ERROR", "message": "...", "details": [...]}}
"""
from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class APIError(Exception):
    """Base class for every deliberate error this API raises."""

    status_code = 500
    code = "INTERNAL_ERROR"

    def __init__(self, message: str, details: list[Any] | None = None) -> None:
        self.message = message
        self.details = details or []
        super().__init__(message)


class ValidationAPIError(APIError):
    """422 - The JSON is valid, but its values do not satisfy the API rules.
    Example:
    - Invalid enum value
    - Missing required field
    - Number outside the allowed range
    """

    status_code = 422
    code = "VALIDATION_ERROR"

    def __init__(self, details: list[Any]) -> None:
        super().__init__("request failed validation against the model's feature schema", details)


class NotFoundAPIError(APIError):
    status_code = 404
    code = "NOT_FOUND"

    def __init__(self, resource: str, resource_id: str) -> None:
        super().__init__(f"{resource} '{resource_id}' was not found")


class PayloadTooLargeAPIError(APIError):
    status_code = 413
    code = "PAYLOAD_TOO_LARGE"

    def __init__(self, limit: int, received: int) -> None:
        super().__init__(f"batch size {received} exceeds the maximum of {limit}")


class ModelUnavailableError(APIError):
    status_code = 503
    code = "MODEL_UNAVAILABLE"

    def __init__(self, reason: str) -> None:
        super().__init__(f"model is not ready to serve predictions: {reason}")


def _envelope(code: str, message: str, details: list[Any]) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details}}


async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    headers = {"Retry-After": "5"} if isinstance(exc, ModelUnavailableError) else None
    return JSONResponse(
        status_code=exc.status_code,
        content=_envelope(exc.code, exc.message, exc.details),
        headers=headers,
    )


async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """
    Convert FastAPI/Pydantic validation errors into the same
    error format used by the rest of the API.
    """
    details = [
        {"field": ".".join(str(p) for p in err["loc"] if p != "body"), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=_envelope("VALIDATION_ERROR", "request body failed schema validation", details),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=_envelope("INTERNAL_ERROR", "an unexpected error occurred", []),
    )
