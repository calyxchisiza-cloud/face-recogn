class ImageDecodeError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class AlignmentError(Exception):
    """The face could not be aligned, or the embedding was unusable."""


class ModelNotReady(Exception):
    def __init__(self, message: str = "The face model is not loaded."):
        super().__init__(message)
        self.message = message


class EnrollmentError(Exception):
    def __init__(self, status_code: int, reason: str, message: str, **extra):
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason
        self.message = message
        self.extra = extra
