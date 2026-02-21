"""
Модуль анализа звонков.
Поддерживает OpenAI и Anthropic. Провайдер выбирается в config.py.
"""

from config import PROVIDER, MODEL, OPENAI_API_KEY, ANTHROPIC_API_KEY
from models import CallAnalysis
from prompts import SYSTEM_PROMPT


def _analyze_openai(transcript: str) -> dict:
    """Анализ через OpenAI (Structured Outputs)."""
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Транскрибация:\n\n{transcript}"},
        ],
        response_format=CallAnalysis,
    )

    result = response.choices[0].message.parsed
    if result is None:
        raise RuntimeError(f"Отказ модели: {response.choices[0].message.refusal}")

    return result.model_dump()


def _analyze_anthropic(transcript: str) -> dict:
    """Анализ через Anthropic (tool use для structured output)."""
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Формируем JSON Schema из Pydantic-модели
    schema = CallAnalysis.model_json_schema()

    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        tools=[
            {
                "name": "call_analysis",
                "description": "Структурированный результат анализа звонка",
                "input_schema": schema,
            }
        ],
        tool_choice={"type": "tool", "name": "call_analysis"},
        messages=[
            {"role": "user", "content": f"Транскрибация:\n\n{transcript}"},
        ],
    )

    # Извлекаем tool_use блок
    for block in response.content:
        if block.type == "tool_use":
            # Валидируем через Pydantic
            result = CallAnalysis.model_validate(block.input)
            return result.model_dump()

    raise RuntimeError("Модель не вернула structured output.")


def analyze_call(transcript: str) -> dict:
    """
    Единая точка входа для анализа звонка.
    Провайдер определяется в config.py → PROVIDER.
    """
    if not transcript.strip():
        raise ValueError("Транскрибация пуста.")

    if PROVIDER == "openai":
        return _analyze_openai(transcript)
    elif PROVIDER == "anthropic":
        return _analyze_anthropic(transcript)
    else:
        raise ValueError(f"Неизвестный провайдер: {PROVIDER}. Используйте 'openai' или 'anthropic'.")
