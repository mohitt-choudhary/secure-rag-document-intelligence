class AppError(Exception):
    """Base application error carrying a safe client-facing message and HTTP status."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "app_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class AuthenticationError(AppError):
    def __init__(self, message: str = "Could not validate credentials") -> None:
        super().__init__(message=message, status_code=401, error_code="authentication_error")


class AuthorizationError(AppError):
    def __init__(self, message: str = "You do not have permission to access this resource") -> None:
        super().__init__(message=message, status_code=403, error_code="authorization_error")


class NotFoundError(AppError):
    def __init__(self, message: str = "Requested resource was not found") -> None:
        super().__init__(message=message, status_code=404, error_code="not_found")


class ConflictError(AppError):
    def __init__(self, message: str = "Resource conflict") -> None:
        super().__init__(message=message, status_code=409, error_code="conflict")


class ValidationError(AppError):
    def __init__(self, message: str = "Invalid input") -> None:
        super().__init__(message=message, status_code=422, error_code="validation_error")


class PayloadTooLargeError(AppError):
    def __init__(self, message: str = "Uploaded file exceeds maximum allowed size") -> None:
        super().__init__(message=message, status_code=413, error_code="payload_too_large")


class DocumentProcessingError(AppError):
    def __init__(self, message: str = "Failed to process PDF document") -> None:
        super().__init__(message=message, status_code=422, error_code="document_processing_error")


class ProviderError(AppError):
    def __init__(self, message: str = "AI provider request failed") -> None:
        super().__init__(message=message, status_code=502, error_code="provider_error")


class RateLimitError(AppError):
    def __init__(self, message: str = "AI provider rate limit exceeded; please retry shortly") -> None:
        super().__init__(message=message, status_code=429, error_code="rate_limit_error")
