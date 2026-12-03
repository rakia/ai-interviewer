"""Application configuration loaded from environment / .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class InterviewConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Matches the env var name used across the cortex-ai monorepo.
    # When set, ChatGoogleGenerativeAI auto-routes to Vertex AI via ADC.
    # Leave unset to use the Gemini Developer API key (GOOGLE_API_KEY) instead.
    vertexai_project: str | None = None
    vertexai_location: str = "us-central1"
    model_name: str = "gemini-2.5-flash"

    max_questions: int = 5
    db_path: str = "interviews.db"
    database_url: str | None = None


def get_config() -> InterviewConfig:
    return InterviewConfig()  # type: ignore[call-arg]
