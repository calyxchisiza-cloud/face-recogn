# Face recognition engine

This service registers people and later decides whether a new face image is one of them. A camera, a website, a desktop app, or a door controller is just a client: it sends an image and must open only when the response says `"access": "granted"`.

The match is cosine similarity on a 512-number ArcFace embedding from InsightFace (`buffalo_l`). The closest registered person is not admitted unless that score clears the threshold (default `0.42`) and is not tied with the runner-up.

## Run it

From this folder, in PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\install_insightface.py
copy .env.example .env
.venv\Scripts\python -m app.cli serve
```

`scripts/install_insightface.py` installs InsightFace 0.7.3 without its optional 3D-mesh extension. That extension needs a C++ compiler and is not used for detection or ArcFace. The API listens on `http://127.0.0.1:8000`. Interactive docs are at `http://127.0.0.1:8000/docs`. The first start downloads the InsightFace model pack (about 300 MB) into `models/`.

Set `API_KEY` in `.env` before this process is reachable from another machine. Clients then send `X-API-Key`.

## Register and identify

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/enroll -F "full_name=Ada Lovelace" -F "external_id=A1" -F "image=@ada.jpg"
curl.exe -X POST http://127.0.0.1:8000/v1/identify -F "image=@probe.jpg"
```

The same calls exist on the command line:

```powershell
.venv\Scripts\python -m app.cli enroll --name "Ada Lovelace" --image ada.jpg --external-id A1
.venv\Scripts\python -m app.cli identify --image probe.jpg
.venv\Scripts\python -m app.cli persons
```

A finished identify call returns HTTP 200 either way. Read `access`. Grant entry only when it is `granted`. A timeout, an HTTP error, or any other value is a deny.

A granted body names the person and the similarity score. An unknown face returns `match_found: false`, `access: "denied"`, `registration_status: "not_found"`, and does not name the closest registered person. That closest candidate is stored on the operator log (`GET /v1/logs`) so the threshold can be tuned.

## What the pipeline checks

1. The image decodes (phone EXIF rotation is applied).
2. Exactly one face is detected. None, or more than one, is a deny.
3. The five facial landmarks can be aligned.
4. Quality: size, blur, brightness, and a frontal pose.
5. ArcFace embedding (512 numbers).
6. Liveness, when a model is configured.
7. Cosine similarity against the stored embeddings. One person can have up to five samples; the best sample counts.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Model, threshold, and how many people are registered |
| POST | `/v1/enroll` | Register a person. Multipart fields: `full_name`, `image`, optional `external_id`, `notes`, `details` (JSON object) |
| POST | `/v1/enroll/base64` | Same registration as JSON: `image_base64`, `full_name`, and the same optional fields |
| GET | `/v1/persons` | List registered people |
| GET | `/v1/persons/{id}` | One person |
| PATCH | `/v1/persons/{id}` | Body `{"status": "active"}` or `"suspended"` |
| DELETE | `/v1/persons/{id}` | Remove the person and their embeddings |
| POST | `/v1/persons/{id}/samples` | Add another photo of the same person |
| POST | `/v1/identify` | Who is this face? Multipart field `image` |
| POST | `/v1/identify/base64` | Same, JSON `{"image_base64": "..."}` |
| POST | `/v1/verify` | Does this face belong to `person_id`? |
| POST | `/v1/verify/base64` | Same check as JSON |
| GET | `/v1/logs?limit=50` | Operator audit trail |

Identify reasons you will actually see:

| `reason` | Meaning |
| --- | --- |
| `match` | Access granted |
| `identity_unknown` | Below the threshold. Access denied |
| `ambiguous_match` | Top two identities are too close. Access denied |
| `person_not_active` | The face matches a suspended person. Access denied |
| `no_face`, `multiple_faces`, `low_detection_confidence` | The picture is not a single clear face |
| `quality_rejected`, `alignment_failed` | The face was not good enough to score |
| `liveness_failed` | The face matched, or was checked, but failed the anti-spoof test |
| `identity_mismatch` | Verify was asked about one person and the face is someone else |
| `verify_failed` | Verify did not clear the threshold |

## Storage

The default database is SQLite at `data/face_engine.db`. Person records and the embedding bytes use SQLAlchemy, so PostgreSQL is the same code:

```text
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/face_engine
```

Cosine comparison stays in the engine. That is the right place while the gallery is people, not millions of rows. Move the search to pgvector later if the gallery grows large. On a host with an ephemeral disk, keep the database off the local file.

## Liveness

Unknown people are rejected by the similarity threshold, not by liveness. Liveness is the separate question "is this a live person, or a photo of someone who is already registered?"

`LIVENESS_MODE=auto` leaves that check off until `models/antispoof.onnx` is present, then requires it. The expected file is a Silent-Face MiniFASNet ONNX model whose real class is index 1. Set `LIVENESS_MODE=required` to fail closed when the file is missing: nobody is enrolled or admitted until the model is there.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

The tests lock the decision rule: five registered identities are admitted, two different unregistered identities are denied, a dark frame of a known person is denied, two faces in one frame are denied, and a failed liveness check cannot grant access.

## Threshold

`FACE_THRESHOLD=0.42` and `FACE_MARGIN=0.08` are access-control defaults for normalized ArcFace embeddings. After real enrollments, read `GET /v1/logs` and compare genuine scores with stranger scores before changing either value. Lowering the threshold is how an unknown person gets in.
