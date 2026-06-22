"""Environment-driven configuration (pydantic-settings).

Single typed source of truth for runtime config across training, serving, and the
infra glue. Values are read from the process environment (and a local ``.env`` for
dev); secrets are wrapped in ``SecretStr`` so they don't leak into logs/reprs.
Import the cached singleton via :func:`get_settings`.
"""

from functools import lru_cache

from pydantic import SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings. Field names map to UPPER_CASE env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── MLflow ──────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "fraud_detection"

    # ── Model serving ───────────────────────────────────
    # Registry alias the API loads; override to a local path for offline dev.
    model_uri: str = "models:/fraud_xgb@champion"
    # Fallback decision threshold; the served model's logged tag takes precedence.
    decision_threshold: float = 0.17

    # ── Artifact store (MinIO / S3-compatible) ──────────
    mlflow_s3_endpoint_url: str = "http://localhost:9000"
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: SecretStr = SecretStr("minioadmin")
    aws_default_region: str = "us-east-1"
    artifact_bucket: str = "mlflow"

    # ── Backend store (Postgres) ────────────────────────
    postgres_user: str = "mlflow"
    postgres_password: SecretStr = SecretStr("mlflow")
    postgres_db: str = "mlflow"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # ── API ─────────────────────────────────────────────
    api_port: int = 8000
    log_level: str = "INFO"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def postgres_uri(self) -> str:
        """SQLAlchemy URI for the MLflow backend store."""
        pwd = self.postgres_password.get_secret_value()
        return (
            f"postgresql://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def artifact_root(self) -> str:
        """Default artifact root in the S3-compatible store."""
        return f"s3://{self.artifact_bucket}"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton (read once per process)."""
    return Settings()
