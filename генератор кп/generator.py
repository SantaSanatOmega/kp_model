"""
Главная функция generate_cp — точка входа для генерации КП.
"""

from .models import AnalysisData, Step1Response, Step2Response
from .llm_chain import run_step1, run_step2
from .assembler import assemble_cp


def generate_cp(analysis_data: dict, template_data: dict) -> dict:
    """
    Генерирует персонализированное Коммерческое Предложение (КП).

    Если данных нет (нет болей) — LLM-шаги пропускаются, поля остаются пустыми.
    Фронтенд может использовать пустые поля для скрытия блоков.

    Args:
        analysis_data: Словарь с результатами анализа звонка.
        template_data: Словарь с шаблоном КП.

    Returns:
        Заполненный словарь — итоговый JSON коммерческого предложения.
    """
    print("=" * 60)
    print("🚀 Генерация коммерческого предложения (КП)")
    print("=" * 60)

    # 1. Валидация входных данных
    print("\n📋 Валидация входных данных...")
    analysis = AnalysisData.model_validate(analysis_data)
    print(f"  ✅ Анализ: {len(analysis.pain_points)} болей, "
          f"{len(analysis.next_steps)} нерешённых вопросов")

    step1_result = None
    step2_result = None

    if analysis.pain_points:
        # 2. Шаг 1: Продавливание болей
        print("\n🔨 Шаг 1: Продавливание болей и поиск упущенных выгод...")
        step1_result = run_step1(analysis)

        # 3. Шаг 2: Три действия для решения
        print("\n🔨 Шаг 2: Генерация 3 действий для решения проблем...")
        step2_result = run_step2(analysis, step1_result)
    else:
        print("\n⚠️  Нет болей (pain_points) — LLM-шаги пропущены.")
        print("    Соответствующие поля в КП будут пустыми.")

    # 4. Шаг 3: Сборка итогового КП
    print("\n📦 Шаг 3: Сборка итогового КП...")
    result_cp = assemble_cp(template_data, step1_result, step2_result, analysis)

    print("\n" + "=" * 60)
    print("✅ КП успешно сгенерировано!")
    print("=" * 60)

    return result_cp

