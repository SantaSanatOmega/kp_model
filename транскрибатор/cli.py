#!/usr/bin/env python3
"""
CLI для транскрибации аудио/видео файлов.

Использование:
    python cli.py transcribe video.mp4
    python cli.py transcribe audio.mp3 --output result.json
    python cli.py transcribe meeting.mp4 --format srt
    python cli.py transcribe lecture.mp3 --no-diarize
"""

from __future__ import annotations

# Подавляем шумные deprecation warnings от torchaudio/urllib3/speechbrain
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")
warnings.filterwarnings("ignore", category=UserWarning, module="speechbrain")
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")
warnings.filterwarnings("ignore", message="Module 'speechbrain.pretrained'")

import json
import os
import logging
import sys

import click
from dotenv import load_dotenv

from transcriber import TranscriptionPipeline

# Загружаем .env
load_dotenv()


def _pick_file():
    """Открывает нативное окно macOS для выбора файла."""
    try:
        import subprocess
        script = '''
        set theFile to choose file with prompt "Выберите аудио/видео файл" of type {"mp3", "mp4", "wav", "m4a", "ogg", "flac", "webm", "mkv"}
        return POSIX path of theFile
        '''
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return None
    except Exception:
        click.echo("⚠️  Не удалось открыть диалог выбора файла.")
        click.echo("Укажите путь к файлу: python cli.py transcribe <путь_к_файлу>")
        return None


def _setup_logging(verbose: bool):
    """Настройка логирования."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
def cli():
    """🎤 Транскрибатор — локальная транскрибация аудио/видео файлов."""
    pass


@cli.command()
@click.argument("file_path", type=click.Path(exists=True), required=False, default=None)
@click.option("--output", "-o", type=click.Path(), help="Файл для сохранения результата")
@click.option(
    "--format", "-f", "output_format",
    type=click.Choice(["json", "txt", "srt"]),
    default="txt",
    help="Формат вывода (json/txt/srt)",
)
@click.option("--language", "-l", type=str, default=None, help="Язык (ru/en), по умолчанию — автоопределение")
@click.option("--no-diarize", is_flag=True, help="Отключить диаризацию спикеров (быстрее)")
@click.option("--min-speakers", type=int, default=None, help="Минимальное число спикеров")
@click.option("--max-speakers", type=int, default=None, help="Максимальное число спикеров")
@click.option("--hf-token", type=str, default=None, help="HuggingFace токен (или через .env)")
@click.option("--initial-prompt", "-p", type=str, default=None, help="Подсказка для Whisper с терминологией предметной области")
@click.option("--verbose", "-v", is_flag=True, help="Подробный вывод")
def transcribe(
    file_path,
    output,
    output_format,
    language,
    no_diarize,
    min_speakers,
    max_speakers,
    hf_token,
    initial_prompt,
    verbose,
):
    """Транскрибирует аудио/видео файл в текст.

    Если FILE_PATH не указан — откроется окно выбора файла.
    """
    # Если файл не указан — открываем диалог выбора
    if file_path is None:
        file_path = _pick_file()
        if not file_path:
            click.echo("❌ Файл не выбран.")
            sys.exit(1)
    _setup_logging(verbose)

    click.echo()
    click.echo("🎤 Транскрибатор")
    click.echo("=" * 40)
    click.echo(f"📁 Файл: {file_path}")
    click.echo(f"📝 Формат: {output_format}")
    click.echo(f"🗣️  Диаризация: {'Нет' if no_diarize else 'Да'}")
    click.echo(f"🌍 Язык: {language or 'авто'}")
    click.echo("=" * 40)
    click.echo()

    try:
        # Запуск пайплайна
        pipeline = TranscriptionPipeline(hf_token=hf_token)
        result = pipeline.run(
            file_path=file_path,
            language=language,
            diarize=not no_diarize,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            initial_prompt=initial_prompt,
        )

        # Сохранение в файл(ы)
        if output:
            base_name = os.path.splitext(output)[0]

            # Сохраняем TXT
            txt_path = f"{base_name}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(result.to_txt())

            # Сохраняем JSON
            json_path = f"{base_name}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

            click.echo(f"\n✅ Результаты сохранены в:\n  - {txt_path}\n  - {json_path}")

        # Вывод в консоль (если файл не указан)
        else:
            # Форматирование для вывода
            if output_format == "json":
                formatted = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
            elif output_format == "srt":
                formatted = result.to_srt()
            else:  # txt
                formatted = result.to_txt()

            click.echo("\n📜 Результат:\n")
            click.echo(formatted)

        # Статистика
        click.echo()
        click.echo("─" * 40)
        click.echo(f"⏱️  Время обработки: {result.processing_time:.1f}с")
        click.echo(f"⏰ Длительность аудио: {result.duration:.1f}с")
        click.echo(f"🌍 Язык: {result.language}")
        click.echo(f"🗣️  Спикеров: {result.speakers_count}")
        click.echo(f"📊 Сегментов: {len(result.segments)}")

    except FileNotFoundError as e:
        click.echo(f"\n❌ Ошибка: {e}", err=True)
        sys.exit(1)
    except ValueError as e:
        click.echo(f"\n❌ Ошибка: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Неожиданная ошибка: {e}", err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    cli()
