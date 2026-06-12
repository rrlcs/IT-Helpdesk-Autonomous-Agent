"""
Central configuration via pydantic-settings.
All values are read from environment variables / .env file.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM & VectorDB
    openai_api_key: str = ""
    llm_model: str = "gpt-4o"
    pinecone_api_key: str = ""
    pinecone_index_name: str = "helpdesk-kb"

    # Database
    db_url: str = "sqlite+aiosqlite:///./helpdesk.db"
    db_path: str = "./helpdesk.db"  # used by aiosqlite checkpointer directly

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "it-helpdesk-agent"

    # ITSM
    servicenow_instance: str = ""
    servicenow_user: str = ""
    servicenow_password: str = ""
    jira_api: str = ""
    jira_url: str = ""
    jira_email: str = ""

    # SLA (minutes)
    p1_sla_minutes: int = 15
    p2_sla_minutes: int = 60

    # Agent behaviour
    confidence_threshold: float = 0.75
    max_react_iterations: int = 10

    # Approved software (comma-separated; in prod this comes from DB)
    approved_software: str = "zoom,slack,vscode,chrome,office365,teams,git,python,nodejs"

    @property
    def approved_software_set(self) -> set[str]:
        return {s.strip().lower() for s in self.approved_software.split(",")}


@lru_cache
def get_settings() -> Settings:
    return Settings()
