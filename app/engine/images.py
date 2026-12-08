import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.errors import ImageDecodeError


def decode_image(data: bytes) -> np.ndarray:
    """Decode an uploaded image to BGR and honor phone EXIF rotation."""
    if not data:
        raise ImageDecodeError("Empty image.")
    try:
        with Image.open(io.BytesIO(data)) as handle:
            rgb = ImageOps.exif_transpose(handle).convert("RGB")
            array = np.array(rgb)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError("The file is not a readable image.") from exc
    if array.ndim != 3 or array.shape[2] != 3 or array.size == 0:
        raise ImageDecodeError("The image has no pixels.")
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def decode_base64_image(value: str, limit: int) -> bytes:
    text = value.strip()
    if not text:
        raise ImageDecodeError("Empty image.")
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    try:
        data = base64.b64decode(text, validate=False)
    except (ValueError, TypeError) as exc:
        raise ImageDecodeError("Invalid base64 image.") from exc
    if not data:
        raise ImageDecodeError("Empty image.")
    if len(data) > limit:
        raise ImageDecodeError("Image exceeds the size limit.")
    return data
