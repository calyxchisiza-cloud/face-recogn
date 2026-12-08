import os
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_database_url() -> str:
    # Vercel functions can write only under /tmp, and that disk is wiped when the instance stops.
    if os.environ.get("VERCEL"):
        return "sqlite:////tmp/face_engine.db"
    return "sqlite:///./data/face_engine.db"


class Settings(BaseSettings):
    """Runtime configuration. Environment variables use the field name in upper case."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = _default_database_url()
    api_key: str = ""
    face_threshold: float = 0.42
    face_margin: float = 0.08
    min_det_score: float = 0.60
    min_face_px: int = 64
    min_blur: float = 20.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    max_yaw: float = 30.0
    max_pitch: float = 25.0
    max_roll: float = 20.0
    liveness_mode: str = "auto"
    liveness_threshold: float = 0.50
    liveness_real_index: int = 1
    antispoof_model_path: str = "models/antispoof.onnx"
    model_name: str = "buffalo_l"
    det_size: int = 640
    model_dir: str = "models"
    load_model_on_startup: bool = True
    cors_origins: str = "*"
    max_samples_per_person: int = 5
    max_image_bytes: int = 8_000_000
    port: int = 8000

    @field_validator("face_threshold", "face_margin", "min_det_score", "liveness_threshold")
    @classmethod
    def unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("must be between 0 and 1")
        return value

    @field_validator("liveness_mode")
    @classmethod
    def known_liveness_mode(cls, value: str) -> str:
        if value not in {"auto", "off", "required"}:
            raise ValueError("liveness_mode must be auto, off, or required")
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "" or raw == "*":
            return ["*"]
        return [part.strip() for part in raw.split(",") if part.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
