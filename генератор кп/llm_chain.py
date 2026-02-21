"""
Цепочка LLM-вызовов для генерации контента КП.

Шаг 1 — Продавливание болей (ПБН) и поиск упущенных выгод.
Шаг 2 — Три конкретных действия для решения проблем клиента.
"""

from openai import OpenAI

from .config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    STEP1_SYSTEM_PROMPT,
    STEP2_SYSTEM_PROMPT,
)
from .models import AnalysisData, Step1Response, Step2Response


def _get_client() -> OpenAI:
    """Возвращает инициализированный OpenAI-совместимый клиент."""
    if not LLM_API_KEY:
        raise ValueError(
            "API-ключ не установлен. Укажите LLM_API_KEY или OPENAI_API_KEY в .env"
        )
    kwargs = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)


# ─── Построение промптов ─────────────────────────────────────────────────────


def _build_step1_user_prompt(analysis: AnalysisData) -> str:
    """Формирует user-промпт для Шага 1 из данных анализа."""
    lines = ["## Данные анализа звонка\n"]

    lines.append(f"**Имя клиента:** {analysis.client_name}")
    lines.append(f"**Компания:** {analysis.client_company}")

    if analysis.client_industry:
        lines.append(f"**Отрасль:** {analysis.client_industry}")
    if analysis.client_size:
        lines.append(f"**Размер и масштаб:** {analysis.client_size}")

    if analysis.client_profile:
        if analysis.client_profile.industry and not analysis.client_industry:
            lines.append(f"**Отрасль:** {analysis.client_profile.industry}")
        if analysis.client_profile.revenue:
            lines.append(f"**Оборот:** {analysis.client_profile.revenue}")
        if analysis.client_profile.team_size:
            lines.append(f"**Команда:** {analysis.client_profile.team_size}")
        if analysis.client_profile.key_services:
            lines.append(f"**Услуги:** {analysis.client_profile.key_services}")

    lines.append("")

    lines.append("### Боли клиента (pain_points):")
    for i, pp in enumerate(analysis.pain_points, 1):
        lines.append(f"{i}. **{pp.pain}** — {pp.detail}")
        if pp.quote:
            lines.append(f"   Цитата: {pp.quote}")

    if analysis.next_steps:
        lines.append("\n### Нерешённые вопросы (next_steps):")
        for ns in analysis.next_steps:
            lines.append(f"- {ns.task} (дедлайн: {ns.deadline})")

    if analysis.assessment:
        lines.append(f"\n**Уровень интереса:** {analysis.assessment.interest_level}")
        lines.append(f"**Блокеры:** {analysis.assessment.deal_blockers}")

    return "\n".join(lines)


def _build_step2_user_prompt(analysis: AnalysisData, step1: Step1Response) -> str:
    """Формирует user-промпт для Шага 2: боли + результат Шага 1."""
    lines = ["## Оригинальные боли клиента\n"]
    for pp in analysis.pain_points:
        lines.append(f"- **{pp.pain}:** {pp.detail}")

    lines.append("\n## Продавленные боли (из Шага 1)\n")
    for ap in step1.agitated_pains:
        lines.append(f"- {ap}")

    lines.append("\n## Упущенные выгоды (из Шага 1)\n")
    for mo in step1.missed_opportunities:
        lines.append(f"- {mo}")

    lines.append("\nНапиши ровно 3 конкретных действия для решения этих проблем.")
    return "\n".join(lines)


# ─── Публичные функции ──────────────────────────────────────────────────────


def run_step1(analysis: AnalysisData) -> Step1Response:
    """
    Шаг 1: Продавливание болей и поиск упущенных выгод.
    Возвращает Step1Response с полями agitated_pains и missed_opportunities.
    """
    client = _get_client()
    user_prompt = _build_step1_user_prompt(analysis)

    print(f"  🔗 Шаг 1 → LLM ({LLM_MODEL}): Продавливание болей...")

    completion = client.beta.chat.completions.parse(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": STEP1_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=Step1Response,
    )

    result = completion.choices[0].message.parsed
    if result is None:
        raise RuntimeError("LLM не вернул структурированный ответ на Шаге 1.")

    print(f"  ✅ Шаг 1 завершён: {len(result.agitated_pains)} болей, "
          f"{len(result.missed_opportunities)} упущенных выгод")
    return result


def run_step2(analysis: AnalysisData, step1: Step1Response) -> Step2Response:
    """
    Шаг 2: Три конкретных действия для решения проблем.
    Возвращает Step2Response с полем solution_steps (ровно 3 элемента).
    """
    client = _get_client()
    user_prompt = _build_step2_user_prompt(analysis, step1)

    print(f"  🔗 Шаг 2 → LLM ({LLM_MODEL}): Генерация 3 шагов решения...")

    completion = client.beta.chat.completions.parse(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": STEP2_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=Step2Response,
    )

    result = completion.choices[0].message.parsed
    if result is None:
        raise RuntimeError("LLM не вернул структурированный ответ на Шаге 2.")

    print(f"  ✅ Шаг 2 завершён: {len(result.solution_steps)} шагов")
    return result
