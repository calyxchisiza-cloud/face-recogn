import base64

from app.engine.decisions import apply_liveness
from app.engine.images import decode_image
from app.engine.liveness import LivenessOutcome, resolve_liveness_mode
from app.schemas import Decision, PersonBrief
from tests.helpers import client_for, enroll, face_files
from tests.images import make_image


NAMES = ["Amara", "Ben", "Chen", "Dina", "Eli"]


def test_marker_survives_image_codec():
    decoded = decode_image(make_image(7, count=1, flag=0))
    assert int(decoded[0, 0, 0]) == 7
    assert int(decoded[0, 1, 0]) == 1
    assert int(decoded[0, 2, 0]) == 0


def test_try_page_is_served(client):
    response = client.get("/try")
    assert response.status_code == 200
    assert "Turn on camera" in response.text
    assert "Save registration" in response.text


def test_health_describes_the_match_rule(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["embedding"] == "arcface"
    assert body["match"] == "cosine"
    assert body["registered_people"] == 0
    assert "granted" in body["grant_rule"]


def test_five_registered_people_and_two_unknowns(client):
    people = []
    for identity, name in enumerate(NAMES, start=1):
        people.append(enroll(client, identity, name, external_id=f"E{identity}"))

    assert len(client.get("/v1/persons").json()) == 5

    for identity, name in enumerate(NAMES, start=1):
        response = client.post("/v1/identify", files=face_files(identity))
        body = response.json()
        assert response.status_code == 200
        assert body["access"] == "granted", body
        assert body["match_found"] is True
        assert body["registration_status"] == "registered"
        assert body["person"]["full_name"] == name
        assert body["person"]["id"] == people[identity - 1]["id"]
        assert body["score"] >= 0.99
        assert "Access granted" in body["message"]
        assert "Match found" in body["message"]

    for stranger in (6, 9):
        response = client.post("/v1/identify", files=face_files(stranger))
        body = response.json()
        assert body["access"] == "denied"
        assert body["match_found"] is False
        assert body["person"] is None
        assert body["registration_status"] == "not_found"
        assert body["reason"] == "identity_unknown"
        assert body["score"] < body["threshold"]
        assert "Access denied" in body["message"]
        assert "Identity unknown" in body["message"]
        assert "not found" in body["message"].lower()
        raw = response.text
        for name in NAMES:
            assert name not in raw


def test_unknown_attempt_is_logged_without_being_treated_as_a_match(client):
    enroll(client, 1, "Amara", external_id="E1")
    client.post("/v1/identify", files=face_files(6))
    logs = client.get("/v1/logs?limit=20").json()
    unknown = next(row for row in logs if row["operation"] == "identify" and row["reason"] == "identity_unknown")
    assert unknown["person_id"] is None
    assert unknown["access"] == "denied"
    assert unknown["details"]["closest_is_not_a_match"] is True
    assert unknown["details"]["closest_person_name"] == "Amara"


def test_bad_quality_does_not_grant_a_known_person(client):
    enroll(client, 1, "Amara")
    response = client.post("/v1/identify", files=face_files(1, dark=True))
    body = response.json()
    assert body["access"] == "denied"
    assert body["match_found"] is False
    assert body["person"] is None
    assert body["reason"] == "quality_rejected"
    assert "too_dark" in body["quality"]["issues"]
    assert body["registration_status"] == "not_evaluated"


def test_no_face_multiple_faces_and_weak_detection_are_denied(client):
    enroll(client, 1, "Amara")
    no_face = client.post("/v1/identify", files=face_files(1, count=0)).json()
    assert no_face["reason"] == "no_face"
    assert no_face["access"] == "denied"
    assert no_face["registration_status"] == "not_evaluated"

    crowd = client.post("/v1/identify", files=face_files(1, count=2)).json()
    assert crowd["reason"] == "multiple_faces"
    assert crowd["access"] == "denied"
    assert crowd["match_found"] is False

    weak = client.post("/v1/identify", files=face_files(1, flag=1)).json()
    assert weak["reason"] == "low_detection_confidence"
    assert weak["access"] == "denied"


def test_duplicate_registration_is_rejected(client):
    enroll(client, 1, "Amara")
    response = client.post("/v1/enroll", data={"full_name": "Someone Else"}, files=face_files(1))
    assert response.status_code == 409
    body = response.json()
    assert body["reason"] == "duplicate_face"
    assert "Amara" in body["message"]
    assert len(client.get("/v1/persons").json()) == 1


def test_suspended_person_is_recognized_but_not_admitted(client):
    amara = enroll(client, 1, "Amara")
    ben = enroll(client, 2, "Ben")
    suspended = client.patch(f"/v1/persons/{amara['id']}", json={"status": "suspended"})
    assert suspended.status_code == 200

    denied = client.post("/v1/identify", files=face_files(1)).json()
    assert denied["access"] == "denied"
    assert denied["match_found"] is True
    assert denied["reason"] == "person_not_active"
    assert denied["person"]["full_name"] == "Amara"
    assert denied["person"]["id"] != ben["id"]
    assert "Access denied" in denied["message"]

    still_open = client.post("/v1/identify", files=face_files(2)).json()
    assert still_open["access"] == "granted"
    assert still_open["person"]["full_name"] == "Ben"


def test_deleted_person_becomes_unknown(client):
    amara = enroll(client, 1, "Amara")
    ben = enroll(client, 2, "Ben")
    deleted = client.delete(f"/v1/persons/{ben['id']}")
    assert deleted.status_code == 204

    unknown = client.post("/v1/identify", files=face_files(2)).json()
    assert unknown["access"] == "denied"
    assert unknown["reason"] == "identity_unknown"
    assert unknown["person"] is None

    kept = client.post("/v1/identify", files=face_files(1)).json()
    assert kept["access"] == "granted"
    assert kept["person"]["id"] == amara["id"]


def test_verify_is_one_to_one(client):
    amara = enroll(client, 1, "Amara")
    enroll(client, 2, "Ben")

    granted = client.post("/v1/verify", data={"person_id": amara["id"]}, files=face_files(1)).json()
    assert granted["access"] == "granted"
    assert granted["person"]["full_name"] == "Amara"

    mismatch = client.post("/v1/verify", data={"person_id": amara["id"]}, files=face_files(2))
    body = mismatch.json()
    assert body["access"] == "denied"
    assert body["reason"] == "identity_mismatch"
    assert body["person"] is None
    assert "Amara" not in mismatch.text
    assert "Ben" not in mismatch.text

    missing = client.post("/v1/verify", data={"person_id": "missing"}, files=face_files(1)).json()
    assert missing["access"] == "denied"
    assert missing["reason"] == "person_not_found"


def test_extra_sample_must_be_the_same_person(client):
    amara = enroll(client, 1, "Amara")
    enroll(client, 2, "Ben")
    added = client.post(f"/v1/persons/{amara['id']}/samples", files=face_files(1))
    assert added.status_code == 201
    assert added.json()["sample_count"] == 2

    stranger = client.post(f"/v1/persons/{amara['id']}/samples", files=face_files(9))
    assert stranger.status_code == 422
    assert stranger.json()["reason"] == "sample_mismatch"

    other = client.post(f"/v1/persons/{amara['id']}/samples", files=face_files(2))
    assert other.status_code == 409
    assert other.json()["reason"] == "duplicate_face"


def test_base64_identify_grants_a_registered_person(client):
    enroll(client, 1, "Amara")
    payload = base64.b64encode(make_image(1)).decode("ascii")
    body = client.post("/v1/identify/base64", json={"image_base64": payload}).json()
    assert body["access"] == "granted"
    assert body["person"]["full_name"] == "Amara"


def test_unreadable_image_is_rejected(client):
    response = client.post("/v1/identify", files={"image": ("x.png", b"this is not an image", "image/png")})
    assert response.status_code == 400
    assert response.json()["reason"] == "invalid_image"


def test_blank_name_is_rejected(client):
    response = client.post("/v1/enroll", data={"full_name": "   "}, files=face_files(1))
    assert response.status_code == 422
    assert response.json()["reason"] == "invalid_name"


def test_api_key_protects_the_engine_but_not_health():
    with client_for(api_key="secret") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/persons").status_code == 401
        allowed = client.get("/v1/persons", headers={"X-API-Key": "secret"})
        assert allowed.status_code == 200


def test_liveness_failure_blocks_a_perfect_match():
    from app.engine.liveness import LivenessOutcome as Outcome

    class Scripted:
        def __init__(self, statuses):
            self.statuses = list(statuses)

        def assess(self, _image, _bbox):
            status = self.statuses.pop(0)
            score = 0.95 if status == "passed" else 0.02
            return Outcome(status, score, "scripted")

    with client_for(liveness=Scripted(["passed", "failed"]), liveness_mode="required") as client:
        enroll(client, 1, "Amara")
        body = client.post("/v1/identify", files=face_files(1)).json()
        assert body["access"] == "denied"
        assert body["reason"] == "liveness_failed"
        assert body["match_found"] is True
        assert body["person"]["full_name"] == "Amara"
        assert "Access denied" in body["message"]


def test_failed_liveness_is_not_enrolled():
    from app.engine.liveness import LivenessOutcome as Outcome

    class AlwaysFail:
        def assess(self, _image, _bbox):
            return Outcome("failed", 0.01, "spoof")

    with client_for(liveness=AlwaysFail(), liveness_mode="required") as client:
        response = client.post("/v1/enroll", data={"full_name": "Amara"}, files=face_files(1))
        assert response.status_code == 422
        assert response.json()["reason"] == "liveness_failed"
        assert client.get("/v1/persons").json() == []


def test_liveness_is_not_consulted_when_disabled():
    class Boom:
        def assess(self, _image, _bbox):
            raise AssertionError("liveness ran while disabled")

    with client_for(liveness=Boom(), liveness_mode="off") as client:
        enroll(client, 1, "Amara")
        body = client.post("/v1/identify", files=face_files(1)).json()
        assert body["access"] == "granted"


def test_apply_liveness_cannot_turn_a_deny_into_a_grant():
    decision = Decision(
        match_found=True,
        access="granted",
        reason="match",
        registration_status="registered",
        message="Match found. Amara. Access granted.",
        score=0.99,
        threshold=0.42,
        person=PersonBrief(id="a", full_name="Amara", status="active"),
        quality=None,
        liveness={"status": "skipped", "score": None, "detail": "disabled"},
        face_count=1,
        gallery_size=1,
        embedding_count=1,
        stopped_at="match",
        stages_completed=["match"],
    )
    denied = apply_liveness(decision, LivenessOutcome("failed", 0.01, "spoof"), "required")
    assert denied.access == "denied"
    assert denied.reason == "liveness_failed"
    untouched = apply_liveness(decision, LivenessOutcome("failed", 0.01, "spoof"), "off")
    assert untouched.access == "granted"


def test_auto_liveness_stays_off_without_a_model_file():
    from app.config import Settings

    mode = resolve_liveness_mode(
        Settings(
            database_url="sqlite://",
            load_model_on_startup=False,
            liveness_mode="auto",
            antispoof_model_path="models/does-not-exist.onnx",
        )
    )
    assert mode == "off"
