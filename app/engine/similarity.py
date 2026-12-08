import numpy as np


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]. Higher means the two faces are closer.

    ArcFace embeddings are compared this way. A value under the configured
    threshold is not a match, even if it is the closest registered person.
    """
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not np.isfinite(denom):
        return -1.0
    score = float(np.dot(a, b) / denom)
    if not np.isfinite(score):
        return -1.0
    return score
