import math

import numpy as np
import pytest

from app.engine.matcher import GalleryEntry, best_score, judge
from app.engine.similarity import cosine_similarity


def unit(index: int) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1.0
    return vector


def person(person_id: str, name: str, vector: np.ndarray, status: str = "active") -> GalleryEntry:
    return GalleryEntry(person_id, name, None, status, {}, vector)


def test_cosine_of_the_same_face_is_one():
    vector = unit(0)
    assert cosine_similarity(vector, vector.copy()) == pytest.approx(1.0)


def test_cosine_of_different_axes_is_zero():
    assert cosine_similarity(unit(0), unit(1)) == pytest.approx(0.0)


def test_unknown_face_is_denied_even_when_it_is_the_closest():
    gallery = [person("a", "Amara", unit(0)), person("b", "Ben", unit(1))]
    outcome = judge(unit(5), gallery, threshold=0.42, margin=0.08)
    assert outcome.kind == "unknown"
    assert outcome.score == pytest.approx(0.0)
    assert outcome.score < 0.42


def test_registered_face_is_granted():
    gallery = [person("a", "Amara", unit(0)), person("b", "Ben", unit(1))]
    outcome = judge(unit(0), gallery, threshold=0.42, margin=0.08)
    assert outcome.kind == "grant"
    assert outcome.entry.person_id == "a"
    assert outcome.score == pytest.approx(1.0)


def test_small_variation_still_matches():
    base = unit(0)
    generator = np.random.default_rng(1)
    noisy = base + 0.02 * generator.standard_normal(512).astype(np.float32)
    noisy = noisy / np.linalg.norm(noisy)
    outcome = judge(noisy, [person("a", "Amara", base)], threshold=0.42, margin=0.08)
    assert outcome.kind == "grant"
    assert outcome.score > 0.9


def test_score_below_threshold_is_unknown_not_ambiguous():
    left = unit(0)
    right = unit(1)
    probe = unit(2)
    outcome = judge(probe, [person("a", "Amara", left), person("b", "Ben", right)], threshold=0.42, margin=0.08)
    assert outcome.kind == "unknown"


def test_lookalikes_are_denied():
    amara = unit(0)
    ben = np.zeros(512, dtype=np.float32)
    ben[0] = 0.99
    ben[1] = math.sqrt(1 - 0.99**2)
    outcome = judge(amara, [person("a", "Amara", amara), person("b", "Ben", ben)], threshold=0.42, margin=0.08)
    assert outcome.kind == "ambiguous"
    assert outcome.score - outcome.second_score < 0.08


def test_suspended_person_does_not_fall_through_to_someone_else():
    gallery = [
        person("a", "Amara", unit(0), status="suspended"),
        person("b", "Ben", unit(1), status="active"),
    ]
    outcome = judge(unit(0), gallery, threshold=0.42, margin=0.08)
    assert outcome.kind == "inactive"
    assert outcome.entry.full_name == "Amara"


def test_empty_gallery_is_unknown():
    outcome = judge(unit(0), [], threshold=0.42, margin=0.08)
    assert outcome.kind == "unknown"
    assert outcome.score is None


def test_several_samples_use_the_best_one():
    gallery = [
        person("a", "Amara", unit(3)),
        person("a", "Amara", unit(0)),
    ]
    outcome = judge(unit(0), gallery, threshold=0.42, margin=0.08)
    assert outcome.kind == "grant"
    assert outcome.score == pytest.approx(1.0)


def test_best_score_returns_none_without_samples():
    assert best_score(unit(0), []) is None
