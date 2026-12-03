import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL


def load_settings() -> OpenRouterSettings:
    load_dotenv(Path.cwd() / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Укажите OPENROUTER_API_KEY в окружении или файле .env.")

    model = os.getenv("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
    return OpenRouterSettings(api_key=api_key, model=model)


def create_client(settings: OpenRouterSettings) -> OpenAI:
    return OpenAI(
        api_key=settings.api_key,
        base_url="https://openrouter.ai/api/v1",
        timeout=10.0,
        max_retries=0,
    )
