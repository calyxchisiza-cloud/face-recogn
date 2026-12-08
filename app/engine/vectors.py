import numpy as np

EMBEDDING_DIM = 512


def normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("embedding is empty or not finite")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        raise ValueError("embedding has zero length")
    return arr / np.float32(norm)


def pack_embedding(vec: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(normalize(vec), dtype=np.float32)
    return arr.tobytes()


def unpack_embedding(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    return arr
