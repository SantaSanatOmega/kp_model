"""
Pydantic-модели для валидации входных данных и Structured Outputs LLM.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


# ─── Модели для analysis.json ───────────────────────────────────────────────


class PainPoint(BaseModel):
    """Боль клиента из анализа звонка."""
    pain: str = Field(default="", alias="title")
    detail: str = Field(default="", alias="description")
    quote: str = ""

    class Config:
        populate_by_name = True


class NextStep(BaseModel):
    """Следующий шаг из анализа."""
    task: str
    owner: str = ""
    deadline: str = ""


class ClientProfile(BaseModel):
    """Профиль клиента."""
    industry: str = ""
    revenue: str = ""
    team_size: str = ""
    key_services: str = ""


class Assessment(BaseModel):
    """Оценка сделки."""
    interest_level: str = ""
    deal_probability: str = ""
    deal_blockers: str = ""


class AnalysisData(BaseModel):
    """Полная структура analysis.json."""
    summary: str = Field(default="", alias="call_summary")
    pain_points: List[PainPoint] = Field(default_factory=list)
    objections: List[str] = Field(default_factory=list)
    next_steps: List[NextStep] = Field(default_factory=list)
    
    # Новые поля для персонализации
    client_name: str = "Клиент"
    client_company: str = "Компания"
    client_industry: Optional[str] = None
    client_size: Optional[str] = None

    client_profile: Optional[ClientProfile] = None
    assessment: Optional[Assessment] = None

    class Config:
        populate_by_name = True


# ─── Structured Outputs от LLM ──────────────────────────────────────────────


class Step1Response(BaseModel):
    """
    Ответ LLM на Шаг 1 — продавливание болей и упущенные выгоды.
    """
    agitated_pains: List[str] = Field(
        ...,
        min_length=2,
        description="Минимум 2 текста, профессионально 'продавливающих' боли клиента (риски, если не решать). Каждый текст — 2-3 предложения.",
    )
    missed_opportunities: List[str] = Field(
        ...,
        min_length=2,
        description="Минимум 2 упущенных выгоды (возможности), которые клиент теряет прямо сейчас. Каждый текст — 2-3 предложения.",
    )


class Step2Response(BaseModel):
    """
    Ответ LLM на Шаг 2 — три конкретных действия для решения проблем.
    """
    solution_steps: List[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Ровно 3 конкретных, экспертных действия (шага) для решения проблем клиента.",
    )
