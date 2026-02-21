"""
Модуль транскрибации аудио/видео файлов.

Использование как библиотеку:
    from transcriber import TranscriptionPipeline

    pipeline = TranscriptionPipeline(hf_token="hf_...")
    result = pipeline.run("video.mp4", diarize=True)

    # Полный текст
    print(result.text)

    # Сегменты с временными метками и спикерами
    for seg in result.segments:
        print(f"[{seg.speaker}] {seg.start:.1f}s: {seg.text}")

    # Экспорт в JSON
    import json
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))

    # Экспорт в SRT (субтитры)
    print(result.to_srt())
"""

from .pipeline import TranscriptionPipeline
from .models import TranscriptionResult, Segment, Word

__all__ = [
    "TranscriptionPipeline",
    "TranscriptionResult",
    "Segment",
    "Word",
]
