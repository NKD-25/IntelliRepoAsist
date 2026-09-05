"""Application configuration.

All settings are read from environment variables prefixed with nothing
(Pydantic reads the field name directly). Defaults keep the app runnable
without any keys configured -- LLM and GitHub features degrade gracefully.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Root of the repo: parent of the directory containing this file.
REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration for the whole application."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Credentials ------------------------------------------------------
    GROQ_API_KEY: str = ""
    GITHUB_TOKEN: str = ""
    GITHUB_WEBHOOK_SECRET: str = ""

    # -- Service ----------------------------------------------------------
    SERVICE_URL: str = "http://localhost:8000"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "info"

    # -- LLM --------------------------------------------------------------
    # Update default as available models on Groq change. Test with:
    #   GET https://api.groq.com/openai/v1/models
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    LLM_TIMEOUT_SECONDS: float = 30.0

    # -- GitHub -----------------------------------------------------------
    GITHUB_API_BASE: str = "https://api.github.com"
    GITHUB_REQUEST_TIMEOUT: float = 30.0

    # -- Static analysis --------------------------------------------------
    TOOL_TIMEOUT_SECONDS: float = 30.0
    MAX_ANALYSIS_FILES: int = 200

    # -- Webhook ----------------------------------------------------------
    # Number of inline review comments to post on high-severity issues.
    MAX_INLINE_COMMENTS: int = 5
    # Respond to GitHub within this many seconds.
    WEBHOOK_RESPONSE_BUFFER_SECONDS: float = 4.5

    # -- Model ------------------------------------------------------------
    # Directory holding model.joblib and feature_config.json
    MODEL_DIR: str = str(REPO_ROOT / "artifacts")

    @property
    def model_dir(self) -> Path:
        """Resolve MODEL_DIR to an absolute path."""
        path = Path(self.MODEL_DIR)
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path

    @property
    def llm_enabled(self) -> bool:
        """True when an LLM provider key is present."""
        return bool(self.GROQ_API_KEY)

    @property
    def github_enabled(self) -> bool:
        """True when a GitHub token is present."""
        return bool(self.GITHUB_TOKEN)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (env loaded once)."""
    return Settings()


# Convenience for modules that want env access without async dependencies.
settings: Settings = get_settings()

# Direct cloud-provider-friendly override so tests can point elsewhere.
os.environ.setdefault("MODEL_DIR", str(settings.model_dir))