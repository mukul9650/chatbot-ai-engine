"""HTTP exception mapping and error codes."""

from fastapi import HTTPException

ERROR_CODES = {
    "UNAUTHORIZED": "invalid_or_missing_auth",
    "FORBIDDEN": "forbidden",
    "NOT_FOUND": "not_found",
    "RATE_LIMITED": "rate_limited",
    "VALIDATION_ERROR": "validation_error",
    "INGEST_FAILED": "ingest_failed",
}


def unauthorized(message: str = "Invalid or missing authentication") -> HTTPException:
    return HTTPException(status_code=401, detail={"code": ERROR_CODES["UNAUTHORIZED"], "message": message})


def forbidden(message: str = "Forbidden") -> HTTPException:
    return HTTPException(status_code=403, detail={"code": ERROR_CODES["FORBIDDEN"], "message": message})


def not_found(message: str = "Resource not found") -> HTTPException:
    return HTTPException(status_code=404, detail={"code": ERROR_CODES["NOT_FOUND"], "message": message})


def rate_limited(retry_after: int = 60) -> HTTPException:
    return HTTPException(
        status_code=429,
        detail={"code": ERROR_CODES["RATE_LIMITED"], "message": "Rate limit exceeded"},
        headers={"Retry-After": str(retry_after)},
    )


def validation_error(message: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": ERROR_CODES["VALIDATION_ERROR"], "message": message},
    )


def ingest_failed(message: str) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": ERROR_CODES["INGEST_FAILED"], "message": message},
    )
