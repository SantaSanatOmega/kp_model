"""
Модели данных для результатов транскрибации.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    """Одно слово с временными метками и спикером."""
    text: str
    start: float  # секунды
    end: float    # секунды
    speaker: str | None = None  # "SPEAKER_00", "SPEAKER_01", ...


@dataclass
class Segment:
    """Сегмент транскрибации (обычно предложение/фраза)."""
    text: str
    start: float
    end: float
    speaker: str | None = None
    words: list[Word] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    """Полный результат транскрибации файла."""
    text: str                          # полный текст
    segments: list[Segment]            # сегменты с timestamps
    language: str                      # определённый язык ("ru", "en", ...)
    duration: float                    # длительность аудио (секунды)
    speakers_count: int = 0            # количество спикеров
    processing_time: float = 0.0       # время обработки (секунды)
    source_file: str = ""              # исходный файл

    def to_dict(self) -> dict:
        """Конвертация в словарь для JSON."""
        return {
            "source_file": self.source_file,
            "language": self.language,
            "duration": round(self.duration, 2),
            "speakers_count": self.speakers_count,
            "processing_time": round(self.processing_time, 2),
            "text": self.text,
            "segments": [
                {
                    "text": seg.text,
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "speaker": seg.speaker,
                    "words": [
                        {
                            "text": w.text,
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                            "speaker": w.speaker,
                        }
                        for w in seg.words
                    ],
                }
                for seg in self.segments
            ],
        }

    def to_txt(self) -> str:
        """Форматирование в читаемый текст для LLM-анализа."""
        lines = []
        for seg in self.segments:
            speaker = f"[{seg.speaker}] " if seg.speaker else ""
            timestamp = f"[{_fmt_time(seg.start)}]"
            lines.append(f"{speaker}{timestamp} {seg.text}")
        return "\n".join(lines)

    def to_srt(self) -> str:
        """Форматирование в SRT (субтитры)."""
        lines = []
        for i, seg in enumerate(self.segments, 1):
            start = _fmt_srt_time(seg.start)
            end = _fmt_srt_time(seg.end)
            speaker = f"[{seg.speaker}] " if seg.speaker else ""
            lines.append(f"{i}")
            lines.append(f"{start} --> {end}")
            lines.append(f"{speaker}{seg.text}")
            lines.append("")
        return "\n".join(lines)


def _fmt_time(seconds: float) -> str:
    """Форматирование времени: MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _fmt_srt_time(seconds: float) -> str:
    """Форматирование времени в SRT формат: HH:MM:SS,mmm."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
