"""Structured exceptions for the PhotoCraft automation adapter."""


class PhotoCraftError(RuntimeError):
    """Base error for PhotoCraft automation failures."""


class PhotoCraftTimeoutError(PhotoCraftError):
    """Raised when a PhotoCraft operation exceeds its timeout."""


class PhotoCraftCommandError(PhotoCraftError):
    """Raised when PhotoCraft returns ok=False for a request."""

    def __init__(self, method: str, message: str, request_id: int | None = None):
        self.method = method
        self.request_id = request_id
        super().__init__(f"PhotoCraft `{method}` failed: {message}")


class PhotoCraftPathError(PhotoCraftError):
    """Raised when a file path is outside the approved read/write roots."""


class PhotoCraftSessionClosedError(PhotoCraftError):
    """Raised when calling an operation on a closed or cancelled session."""
