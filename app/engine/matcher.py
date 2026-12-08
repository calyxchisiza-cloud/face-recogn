from dataclasses import dataclass

import numpy as np

from app.engine.similarity import cosine_similarity
from app.schemas import PersonBrief


@dataclass
class GalleryEntry:
    person_id: str
    full_name: str
    external_id: str | None
    status: str
    details: dict
    embedding: np.ndarray


@dataclass
class RankOutcome:
    kind: str
    score: float | None
    second_score: float | None
    entry: GalleryEntry | None
    second: GalleryEntry | None


def rank_gallery(probe: np.ndarray, gallery: list[GalleryEntry]) -> list[tuple[GalleryEntry, float]]:
    """Best cosine score per person. Several samples of one person count as one identity."""
    best: dict[str, tuple[GalleryEntry, float]] = {}
    probe_arr = np.asarray(probe)
    for entry in gallery:
        if np.asarray(entry.embedding).shape != probe_arr.shape:
            continue
        score = cosine_similarity(probe_arr, entry.embedding)
        current = best.get(entry.person_id)
        if current is None or score > current[1]:
            best[entry.person_id] = (entry, score)
    return sorted(best.values(), key=lambda item: item[1], reverse=True)


def best_score(probe: np.ndarray, entries: list[GalleryEntry]) -> float | None:
    ranked = rank_gallery(probe, entries)
    if not ranked:
        return None
    return ranked[0][1]


def judge(probe: np.ndarray, gallery: list[GalleryEntry], threshold: float, margin: float) -> RankOutcome:
    """Decide 1:N identification.

    The closest person is not granted access unless they clear the threshold
    and are separated from the runner-up. A suspended top match does not fall
    through to someone else.
    """
    ranked = rank_gallery(probe, gallery)
    if not ranked:
        return RankOutcome("unknown", None, None, None, None)

    entry, score = ranked[0]
    second_entry = ranked[1][0] if len(ranked) > 1 else None
    second_score = ranked[1][1] if len(ranked) > 1 else None

    if score < threshold:
        return RankOutcome("unknown", score, second_score, entry, second_entry)
    if second_score is not None and (score - second_score) < margin:
        return RankOutcome("ambiguous", score, second_score, entry, second_entry)
    if entry.status != "active":
        return RankOutcome("inactive", score, second_score, entry, second_entry)
    return RankOutcome("grant", score, second_score, entry, second_entry)


def brief(entry: GalleryEntry) -> PersonBrief:
    return PersonBrief(
        id=entry.person_id,
        full_name=entry.full_name,
        external_id=entry.external_id,
        status=entry.status,
        details=dict(entry.details or {}),
    )
