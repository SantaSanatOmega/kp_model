# 🎤 Транскрибатор

Локальный инструмент для транскрибации аудио и видео файлов с поддержкой диаризации (распознавания спикеров). Оптимизирован для работы на Apple Silicon (M2/M3) с использованием `mlx-whisper` и `pyannote-audio`.

## ✨ Возможности

- **Транскрибация офлайн**: используем `mlx-whisper` (`large-v3-turbo`) для быстрой и точной расшифровки текста на уровне устройства.
- **Диаризация**: разделение речи по спикерам с помощью `pyannote-audio`.
- **Поддержка форматов**: MP3, MP4, WAV, M4A, OGG, FLAC, WEBM, MKV.
- **Форматы экспорта**: TXT, JSON, SRT (с таймкодами и разбивкой).
- **Терминология**: возможность задать _initial_prompt_ для лучшего распознавания бизнес-терминов, названий компаний и аббревиатур.
- **CLI интерфейс**: удобная консольная утилита с авто-определением языка и прогресс-логами.

## 🛠 Установка

### 1. Системные зависимости
Вам потребуется установленный `ffmpeg` для извлечения аудио из видео-форматов:
```bash
brew install ffmpeg
```

### 2. Python окружение
Рекомендуется использовать Python 3.10+:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Токен HuggingFace
Для работы диаризации (pyannote) требуется авторизация:
1. Зарегистрируйтесь на HuggingFace.
2. Примите условия использования моделей [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) и [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
3. Создайте Access Token (с правами Read).
4. Скопируйте файл конфигурации:
   ```bash
   cp .env.example .env
   ```
5. Вставьте ваш токен в `.env`.

## 🚀 Использование (CLI)

Вы можете использовать `cli.py` для транскрибации файлов:

```bash
# Базовое использование (откроется диалог выбора файла)
python cli.py transcribe

# Указать файл напрямую 
python cli.py transcribe video.mp4

# Отключить диаризацию (работает быстрее)
python cli.py transcribe audio.mp3 --no-diarize

# Указать формат вывода (json, srt, txt)
python cli.py transcribe meeting.mp4 --format srt --output result.srt

# Задать терминологию для лучшего распознавания
python cli.py transcribe interview.wav --initial-prompt "Astana Hub, МФА, B2B, стартап"
```

## 🏗 Архитектура

- `cli.py` — Точка входа, команды CLI (основано на Click).
- `transcriber/pipeline.py` — Главный пайплайн подготовки данных (сбор аудио, транскрибация, комбинирование с диаризацией).
- `transcriber/transcriber.py` — Модуль интеграции с `mlx-whisper`.
- `transcriber/diarizer.py` — Интеграция с `pyannote` с monkey-патчами совместимости для свежих версий HF/Torch.
- `transcriber/audio_extractor.py` — Извлечение и конвертация аудио в 16kHz mono (оптимально для Whisper).
- `transcriber/models.py` — Датаклассы результатов (Word, Segment, TranscriptionResult).
