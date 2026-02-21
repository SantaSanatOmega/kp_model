"""
Транскрибация аудио через mlx-whisper.
Оптимизирован для Apple Silicon (M2) через MLX framework.
"""

from __future__ import annotations

import logging

import mlx_whisper

from .models import Word, Segment

logger = logging.getLogger(__name__)

# Модель по умолчанию — лучший баланс скорости и качества для M2
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"

# Промпт по умолчанию для бизнес-звонков — помогает Whisper правильно
# распознавать доменную лексику (числа, термины, названия)
DEFAULT_INITIAL_PROMPT = (
    "Транскрибация бизнес-звонка. Термины: Astana Hub, МФА, "
    "упрощённая система налогообложения, инфлюенсер-маркетинг, "
    "юридическое лицо, налоговый кодекс, оборот в миллионах тенге, "
    "перераспределяем, Узбекистан, листинг, квота продажи, "
    "юридическая единица, порядка, миллионов."
)


def transcribe(
    audio_path: str,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    initial_prompt: str | None = None,
) -> dict:
    """
    Транскрибирует аудиофайл.

    Args:
        audio_path: Путь к WAV файлу (16kHz mono).
        model: Название модели mlx-whisper.
        language: Код языка ("ru", "en") или None для автоопределения.
        initial_prompt: Подсказка для модели с терминологией предметной области.
                        Если None — используется DEFAULT_INITIAL_PROMPT.

    Returns:
        dict с ключами: text, segments, language
    """
    prompt = initial_prompt if initial_prompt is not None else DEFAULT_INITIAL_PROMPT
    logger.info(f"Начинаю транскрибацию: модель={model}")

    # Параметры транскрибации
    options = {
        "path_or_hf_repo": model,
        "word_timestamps": True,
        "verbose": False,
        "initial_prompt": prompt,
    }

    if language:
        options["language"] = language
        logger.info(f"Язык задан вручную: {language}")
    else:
        logger.info("Язык будет определён автоматически")

    # Запуск транскрибации
    result = mlx_whisper.transcribe(audio_path, **options)

    detected_language = result.get("language", "unknown")
    logger.info(f"Язык определён: {detected_language}")

    # Преобразуем в наши модели
    segments = _parse_segments(result.get("segments", []))

    logger.info(f"Транскрибация завершена: {len(segments)} сегментов")

    return {
        "text": result.get("text", "").strip(),
        "segments": segments,
        "language": detected_language,
    }


def _parse_segments(raw_segments: list) -> list[Segment]:
    """Парсит сегменты из результата mlx-whisper."""
    segments = []

    for raw in raw_segments:
        # Парсим слова с timestamps
        words = []
        for w in raw.get("words", []):
            words.append(Word(
                text=w.get("word", "").strip(),
                start=w.get("start", 0.0),
                end=w.get("end", 0.0),
            ))

        segment = Segment(
            text=raw.get("text", "").strip(),
            start=raw.get("start", 0.0),
            end=raw.get("end", 0.0),
            words=words,
        )
        segments.append(segment)

    return segments
