"""
Конфигурация проекта.
Поменяйте PROVIDER и MODEL, чтобы переключиться на другую LLM.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Провайдер LLM ───────────────────────────────────────────────────────────
# Поддерживаемые: "openai", "anthropic"
PROVIDER = "openai"

# ── Модели ───────────────────────────────────────────────────────────────────
# OpenAI:    "gpt-4o", "gpt-4o-mini", "gpt-5-nano-2025-08-07"
# Anthropic: "claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"
MODEL = "gpt-5-nano-2025-08-07"

# ── API-ключи (берутся из .env) ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
