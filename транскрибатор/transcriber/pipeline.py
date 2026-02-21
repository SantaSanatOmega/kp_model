"""
Пайплайн транскрибации: объединяет транскрибацию и диаризацию.
"""

from __future__ import annotations

import logging
import time
import os

from .audio_extractor import extract_audio, get_audio_duration
from .transcriber import transcribe
from .diarizer import Diarizer
from .models import TranscriptionResult, Segment, Word

logger = logging.getLogger(__name__)


class TranscriptionPipeline:
    """
    Основной пайплайн транскрибации.

    Использование:
        pipeline = TranscriptionPipeline(hf_token="hf_...")
        result = pipeline.run("video.mp4")
        print(result.text)
    """

    def __init__(
        self,
        hf_token: str | None = None,
        model: str | None = None,
        initial_prompt: str | None = None,
    ):
        """
        Args:
            hf_token: HuggingFace токен для pyannote (или через HF_TOKEN env).
            model: Модель mlx-whisper. По умолчанию large-v3-turbo.
            initial_prompt: Подсказка для Whisper с терминологией предметной области.
        """
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self.model = model
        self.initial_prompt = initial_prompt
        self._diarizer = None

    def run(
        self,
        file_path: str,
        language: str | None = None,
        diarize: bool = True,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        """
        Запускает полный пайплайн транскрибации.

        Args:
            file_path: Путь к MP3/MP4/WAV файлу.
            language: Код языка ("ru", "en") или None для автоопределения.
            diarize: Выполнять ли диаризацию спикеров.
            min_speakers: Мин. ожидаемое число спикеров.
            max_speakers: Макс. ожидаемое число спикеров.

        Returns:
            TranscriptionResult с полным текстом, сегментами и метаданными.
        """
        start_time = time.time()

        # Шаг 1: Извлечение аудио
        logger.info("=" * 50)
        logger.info("Шаг 1/3: Извлечение аудио")
        logger.info("=" * 50)
        wav_path = extract_audio(file_path)
        duration = get_audio_duration(file_path)

        # Шаг 2: Транскрибация
        logger.info("=" * 50)
        logger.info("Шаг 2/3: Транскрибация (mlx-whisper)")
        logger.info("=" * 50)
        transcribe_opts = {"audio_path": wav_path}
        if self.model:
            transcribe_opts["model"] = self.model
        if language:
            transcribe_opts["language"] = language

        # initial_prompt: приоритет — аргумент run() > конструктор
        prompt = initial_prompt if initial_prompt is not None else self.initial_prompt
        if prompt is not None:
            transcribe_opts["initial_prompt"] = prompt

        tr_result = transcribe(**transcribe_opts)

        # Шаг 3: Диаризация (опционально)
        diarization_segments = []
        speakers_count = 0

        if diarize:
            logger.info("=" * 50)
            logger.info("Шаг 3/3: Диаризация спикеров (pyannote)")
            logger.info("=" * 50)
            try:
                if self._diarizer is None:
                    self._diarizer = Diarizer(hf_token=self.hf_token)
                diarization_segments = self._diarizer.diarize(
                    wav_path,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                )
                speakers_count = len(set(s["speaker"] for s in diarization_segments))
            except Exception as e:
                logger.warning(f"Диаризация не удалась: {e}. Продолжаю без спикеров.")
        else:
            logger.info("Шаг 3/3: Диаризация пропущена (--no-diarize)")

        # Шаг 4: Фильтрация мусорных сегментов
        filtered_segments = _filter_garbage_segments(tr_result["segments"])
        logger.info(
            f"Фильтрация: {len(tr_result['segments'])} → {len(filtered_segments)} сегментов"
        )

        # Шаг 5: Совмещение результатов
        segments = _merge_transcription_and_diarization(
            filtered_segments,
            diarization_segments,
        )

        # Шаг 6: Fallback-спикер для сегментов без спикера
        segments = _fill_missing_speakers(segments)

        processing_time = time.time() - start_time

        # Пересобираем полный текст из отфильтрованных сегментов
        clean_text = " ".join(seg.text for seg in segments).strip()

        result = TranscriptionResult(
            text=clean_text,
            segments=segments,
            language=tr_result["language"],
            duration=duration,
            speakers_count=speakers_count,
            processing_time=processing_time,
            source_file=file_path,
        )

        logger.info("=" * 50)
        logger.info(
            f"Готово! Время: {processing_time:.1f}с, "
            f"Сегментов: {len(segments)}, "
            f"Спикеров: {speakers_count}"
        )
        logger.info("=" * 50)

        # Убираем временный файл
        _cleanup_temp(wav_path)

        return result


def _filter_garbage_segments(segments: list[Segment]) -> list[Segment]:
    """
    Фильтрует мусорные сегменты:
    - Пустой текст
    - Слишком короткие (< 0.1 сек)
    - Повторяющиеся timestamps (галлюцинации Whisper в конце аудио)
    - Одинаковый текст подряд (≥ 2 раз = hallucination)
    - Одиночные буквы/символы (мусор)
    - ALL CAPS текст (Whisper галлюцинации фоновых звуков)
    """
    if not segments:
        return segments

    filtered = []
    seen_timestamps = {}
    consecutive_same_text = 0
    prev_text = None

    for seg in segments:
        text = seg.text.strip()

        # Пропускаем пустой текст
        if not text:
            continue

        # Пропускаем одиночные символы/буквы (мусор)
        if len(text) <= 2:
            continue

        # Пропускаем слишком короткие сегменты с мусорным текстом
        duration = seg.end - seg.start
        if duration < 0.1 and len(text) < 5:
            continue

        # Пропускаем сегменты нулевой длительности
        if duration <= 0:
            continue

        # Пропускаем повторяющиеся timestamps (hallucination detection)
        ts_key = (round(seg.start, 1), round(seg.end, 1))
        seen_timestamps[ts_key] = seen_timestamps.get(ts_key, 0) + 1
        if seen_timestamps[ts_key] > 2:
            continue

        # Детекция повторяющегося текста подряд (Whisper hallucination)
        if text == prev_text:
            consecutive_same_text += 1
        else:
            consecutive_same_text = 0
            prev_text = text

        if consecutive_same_text >= 2:
            continue

        # ALL CAPS текст — галлюцинации Whisper для фоновых звуков
        # ("ТРЕВОЖНАЯ МУЗЫКА", "МУЗЫКА" и т.п.)
        words = text.split()
        if all(w.isupper() and len(w) > 1 for w in words):
            continue

        # Пропускаем известные мусорные паттерны
        if text in ("Продолжение следует...", "Продолжение следует"):
            continue

        filtered.append(seg)

    return filtered


def _merge_transcription_and_diarization(
    segments: list[Segment],
    diarization: list[dict],
) -> list[Segment]:
    """
    Совмещает сегменты транскрибации со спикерами из диаризации.
    Назначает спикера каждому сегменту и слову по пересечению временных интервалов.
    """
    if not diarization:
        return segments

    merged = []
    for seg in segments:
        # Находим спикера для сегмента (по максимальному пересечению)
        speaker = _find_speaker(seg.start, seg.end, diarization)
        
        # Назначаем спикеров словам
        words_with_speakers = []
        for word in seg.words:
            word_speaker = _find_speaker(word.start, word.end, diarization)
            words_with_speakers.append(Word(
                text=word.text,
                start=word.start,
                end=word.end,
                speaker=word_speaker,
            ))

        merged.append(Segment(
            text=seg.text,
            start=seg.start,
            end=seg.end,
            speaker=speaker,
            words=words_with_speakers,
        ))

    return merged


def _find_speaker(start: float, end: float, diarization: list[dict]) -> str | None:
    """Находит спикера для временного интервала по максимальному пересечению."""
    best_speaker = None
    best_overlap = 0.0

    for d in diarization:
        # Вычисляем пересечение
        overlap_start = max(start, d["start"])
        overlap_end = min(end, d["end"])
        overlap = max(0.0, overlap_end - overlap_start)

        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = d["speaker"]

    return best_speaker


def _fill_missing_speakers(segments: list[Segment]) -> list[Segment]:
    """
    Назначает спикера сегментам, у которых он отсутствует (None).
    Стратегия: берём спикера ближайшего соседа (предыдущего или следующего).
    """
    if not segments:
        return segments

    # Первый проход: заполняем от предыдущего спикера (forward)
    last_speaker = None
    for seg in segments:
        if seg.speaker is not None:
            last_speaker = seg.speaker
        elif last_speaker is not None:
            seg.speaker = last_speaker

    # Второй проход: заполняем от следующего спикера (backward)
    # Для случаев, когда первые сегменты без спикера
    next_speaker = None
    for seg in reversed(segments):
        if seg.speaker is not None:
            next_speaker = seg.speaker
        elif next_speaker is not None:
            seg.speaker = next_speaker

    return segments


def _cleanup_temp(wav_path: str):
    """Удаляет временные файлы."""
    try:
        if "/tmp/" in wav_path or "transcriber_" in wav_path:
            os.remove(wav_path)
            parent = os.path.dirname(wav_path)
            if os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
    except OSError:
        pass
