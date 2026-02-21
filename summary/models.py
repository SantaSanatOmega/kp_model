"""Pydantic-модели для структурированного вывода."""

from pydantic import BaseModel, Field


class PainPoint(BaseModel):
    title: str = Field(description="Краткое название боли (3-7 слов)")
    description: str = Field(description="Подробное описание: что именно болит, почему это проблема для бизнеса")
    category: str = Field(description="Категория: taxes | margin | operations | compliance | growth | competition | costs | other")
    severity: str = Field(description="low | medium | high | critical")
    quote: str = Field(description="Дословная цитата клиента из транскрибации")


class UnresolvedQuestion(BaseModel):
    question: str = Field(description="Вопрос, который клиент задал, но НЕ получил чёткого ответа")
    context: str = Field(description="В каком контексте прозвучал вопрос")
    quote: str = Field(description="Дословная цитата вопроса клиента")


class Objection(BaseModel):
    objection: str = Field(description="Возражение, сомнение или опасение клиента")
    context: str = Field(description="Что именно вызвало это возражение")
    quote: str = Field(description="Дословная цитата клиента")


class ManagerError(BaseModel):
    error: str = Field(description="Что менеджер сделал не так или упустил")
    impact: str = Field(description="Как это повлияло на разговор")


class CallAnalysis(BaseModel):
    client_name: str = Field(description="Имя клиента (как к нему обращались в разговоре). Если не упомянуто — 'не указано'")
    client_company: str = Field(description="Название компании клиента (если упомянуто). Если не упомянуто — 'не указано'")
    client_industry: str = Field(description="Сфера деятельности компании клиента")
    client_size: str = Field(description="Оборот, штат, масштаб бизнеса (цифры из разговора)")
    call_summary: str = Field(description="Краткая суть звонка (2-3 предложения)")

    pain_points: list[PainPoint] = Field(description="Все боли и проблемы бизнеса клиента (минимум 3-5 разных)")
    unresolved_questions: list[UnresolvedQuestion] = Field(description="Вопросы клиента, на которые он НЕ получил чёткого ответа")
    objections: list[Objection] = Field(description="Возражения, сомнения и опасения клиента")
    manager_errors: list[ManagerError] = Field(description="Ошибки и упущения менеджера")
