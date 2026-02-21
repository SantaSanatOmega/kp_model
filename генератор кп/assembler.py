"""
Сборщик итогового КП — вставляет результаты LLM в шаблон.

Логика: если данных нет — оставляем поле пустым (None / [] / ""),
чтобы фронтенд мог определить, какие блоки скрыть.
"""

import copy
from datetime import date
from typing import Optional

from .models import AnalysisData, Step1Response, Step2Response


# Иконки для фактов (боли и упущенные выгоды)
PAIN_ICONS = ["🔥", "⚠️", "💸", "📉", "🚨", "❗"]
OPPORTUNITY_ICONS = ["💡", "🚀", "📈", "✨", "💰", "🎯"]

# Мусор, который LLM иногда «пропускает» в Structured Outputs
_JUNK_MARKERS = ["type\":", "title\":", "Step1Response", "Step2Response"]


def _is_clean(text: str) -> bool:
    """Проверяет, что текст не содержит технического мусора от LLM."""
    if not text or len(text.strip()) < 10:
        return False
    return not any(j in text for j in _JUNK_MARKERS)


def assemble_cp(
    template: dict,
    step1: Optional[Step1Response],
    step2: Optional[Step2Response],
    analysis: AnalysisData,
) -> dict:
    """
    Шаг 3: Собирает итоговое КП.

    Если данных нет (step1/step2 is None, или массивы пустые) — оставляет
    соответствующие поля пустыми, чтобы фронтенд мог скрыть эти блоки.
    """
    cp = copy.deepcopy(template)

    # ─── Мета-поля: оставляем пустыми, если НЕТ во входных данных ────────
    # Фронтенд заполнит их отдельно или скроет.
    cp["company_slug"] = ""
    cp["from"] = {"name": "", "company": "", "logo": ""}

    # ─── Персонализация получателя ───────────────────────────────────────
    _set = lambda v: v and v.lower() not in ("", "не указано", "компания", "клиент")

    if _set(analysis.client_name):
        cp["to"]["name"] = analysis.client_name
    else:
        cp["to"]["name"] = ""

    if _set(analysis.client_company):
        cp["to"]["company"] = analysis.client_company
    elif _set(analysis.client_industry):
        cp["to"]["company"] = analysis.client_industry
    elif analysis.client_profile and _set(analysis.client_profile.industry):
        cp["to"]["company"] = analysis.client_profile.industry
    else:
        cp["to"]["company"] = ""

    cp["to"]["logo"] = ""

    # ─── Дата ────────────────────────────────────────────────────────────
    cp["date"] = date.today().isoformat()

    # ─── Facts: продавленные боли + упущенные выгоды ─────────────────────
    if step1 and (step1.agitated_pains or step1.missed_opportunities):
        facts = []
        for i, pain in enumerate(filter(_is_clean, step1.agitated_pains)):
            facts.append({
                "icon": PAIN_ICONS[i % len(PAIN_ICONS)],
                "title": _extract_title(pain),
                "description": pain,
            })
        for i, opp in enumerate(filter(_is_clean, step1.missed_opportunities)):
            facts.append({
                "icon": OPPORTUNITY_ICONS[i % len(OPPORTUNITY_ICONS)],
                "title": _extract_title(opp),
                "description": opp,
            })
        cp["facts"] = facts if facts else []
    else:
        cp["facts"] = []  # пусто — фронтенд скроет

    # ─── Steps: 3 шага решения ──────────────────────────────────────────
    if step2 and step2.solution_steps:
        steps = []
        step_icons = ["1️⃣", "2️⃣", "3️⃣"]
        for i, step_text in enumerate(step2.solution_steps):
            title, description = _split_step(step_text)
            steps.append({
                "title": f"{step_icons[i % 3]} {title}",
                "description": description,
            })
        cp["steps"] = steps
    else:
        cp["steps"] = []  # пусто — фронтенд скроет

    # ─── Headline / Subheadline ──────────────────────────────────────────
    if step1:
        clean_pains = [p for p in step1.agitated_pains if _is_clean(p)]
        clean_opps = [o for o in step1.missed_opportunities if _is_clean(o)]

        if clean_pains:
            cp["subheadline"] = _truncate(clean_pains[0], 200)
        else:
            cp["subheadline"] = ""

        if clean_opps:
            cp["headline"] = _truncate(clean_opps[0], 120)
        else:
            cp["headline"] = ""
    else:
        cp["headline"] = ""
        cp["subheadline"] = ""

    # ─── Pricing / CTA / Testimonials: оставляем из шаблона ─────────────
    # Если в шаблоне пусто — они и останутся пустыми. Фронтенд решит.

    return cp


# ─── Вспомогательные функции ─────────────────────────────────────────────────


def _extract_title(text: str, max_len: int = 60) -> str:
    """Извлекает короткий заголовок из текста (первое предложение или обрезка)."""
    for sep in [".", "!", ";"]:
        pos = text.find(sep)
        if 0 < pos <= max_len:
            return text[:pos]

    if len(text) <= max_len:
        return text

    truncated = text[:max_len].rsplit(" ", 1)[0]
    return truncated + "…"


def _split_step(text: str):
    """Разделяет текст шага на title и description."""
    dot_pos = text.find(".")
    if 0 < dot_pos <= 80:
        return text[:dot_pos].strip(), text[dot_pos + 1:].strip()

    colon_pos = text.find(":")
    if 0 < colon_pos <= 80:
        return text[:colon_pos].strip(), text[colon_pos + 1:].strip()

    words = text.split()
    if len(words) > 6:
        return " ".join(words[:5]) + "…", text
    return text, ""


def _truncate(text: str, max_len: int) -> str:
    """Обрезает текст до max_len символов по границе слова."""
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"
