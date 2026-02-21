"""
Извлечение и подготовка аудио из медиафайлов.
Конвертирует MP4/MP3/и др. в WAV 16kHz mono (оптимальный формат для Whisper).
"""

from __future__ import annotations

import os
import tempfile
import logging
from pathlib import Path

from pydub import AudioSegment

logger = logging.getLogger(__name__)

# Поддерживаемые входные форматы
SUPPORTED_FORMATS = {".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mkv"}

# Параметры для Whisper
TARGET_SAMPLE_RATE = 16000  # 16kHz
TARGET_CHANNELS = 1          # mono


def validate_file(file_path: str) -> Path:
    """Проверяет что файл существует и имеет поддерживаемый формат."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Неподдерживаемый формат: {path.suffix}. "
            f"Поддерживаемые форматы: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    return path


def extract_audio(file_path: str, output_dir: str | None = None) -> str:
    """
    Извлекает аудио из медиафайла и конвертирует в WAV 16kHz mono.

    Args:
        file_path: Путь к входному файлу (MP3, MP4, и т.д.)
        output_dir: Директория для сохранения WAV. Если None — используется temp.

    Returns:
        Путь к WAV файлу.
    """
    path = validate_file(file_path)
    logger.info(f"Загрузка аудио из: {path.name}")

    # Формат для pydub
    fmt = path.suffix.lower().lstrip(".")
    # MP4/MKV/WebM → нужно указать формат явно
    if fmt in ("mp4", "m4a", "mkv", "webm"):
        fmt = fmt  # pydub поймёт через ffmpeg

    # Загрузка аудио
    audio = AudioSegment.from_file(str(path), format=fmt)

    # Конвертация в 16kHz mono
    audio = audio.set_frame_rate(TARGET_SAMPLE_RATE)
    audio = audio.set_channels(TARGET_CHANNELS)

    # Определяем путь для сохранения
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        wav_path = os.path.join(output_dir, f"{path.stem}.wav")
    else:
        tmp_dir = tempfile.mkdtemp(prefix="transcriber_")
        wav_path = os.path.join(tmp_dir, f"{path.stem}.wav")

    # Экспорт в WAV
    audio.export(wav_path, format="wav")
    duration = len(audio) / 1000.0  # миллисекунды → секунды

    logger.info(f"Аудио извлечено: {duration:.1f} сек, сохранено в {wav_path}")
    return wav_path


def get_audio_duration(file_path: str) -> float:
    """Возвращает длительность аудио в секундах."""
    path = validate_file(file_path)
    fmt = path.suffix.lower().lstrip(".")
    audio = AudioSegment.from_file(str(path), format=fmt)
    return len(audio) / 1000.0
