"""
Speaker diarization через pyannote-audio.
Определяет кто говорит в каждый момент времени.
"""

from __future__ import annotations

import logging
import os

from pyannote.audio import Pipeline as PyannotePipeline

logger = logging.getLogger(__name__)

# Модель диаризации
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


class Diarizer:
    """Диаризация спикеров через pyannote-audio."""

    def __init__(self, hf_token: str | None = None):
        """
        Args:
            hf_token: HuggingFace токен для доступа к модели pyannote.
                      Если None — берётся из переменной HF_TOKEN.
        """
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        if not self.hf_token:
            raise ValueError(
                "Необходим HuggingFace токен. "
                "Установите переменную HF_TOKEN или передайте hf_token параметром."
            )
        self._pipeline = None

    def _load_pipeline(self):
        """Ленивая загрузка модели (с обходом багов pyannote/huggingface_hub/torch)."""
        if self._pipeline is not None:
            return

        logger.info(f"Загрузка модели диаризации: {DEFAULT_DIARIZATION_MODEL}")

        # Ставим HF_TOKEN в env — huggingface_hub читает его автоматически
        os.environ["HF_TOKEN"] = self.hf_token

        # === Применяем monkey-patches ===
        patches = _apply_pyannote_patches()

        try:
            self._pipeline = PyannotePipeline.from_pretrained(
                DEFAULT_DIARIZATION_MODEL,
                use_auth_token=self.hf_token,
            )
        finally:
            _restore_patches(patches)

        # === GPU/MPS ускорение ===
        import torch
        if torch.backends.mps.is_available():
            self._pipeline.to(torch.device("mps"))
            self._pipeline.segmentation_batch_size = 64
            self._pipeline.embedding_batch_size = 64
            # Увеличиваем шаг сегментации (0.1 -> 0.25) для ускорения в 2.5x
            # (немного снижает точность границ, но критично для скорости)
            self._pipeline.segmentation_step = 0.25 
            logger.info("Модель диаризации загружена → MPS (Apple GPU)")
        elif torch.cuda.is_available():
            self._pipeline.to(torch.device("cuda"))
            self._pipeline.segmentation_batch_size = 64
            self._pipeline.embedding_batch_size = 64
            self._pipeline.segmentation_step = 0.25
            logger.info("Модель диаризации загружена → CUDA GPU")
        else:
            logger.info("Модель диаризации загружена → CPU")

    def diarize(
        self,
        audio_path: str,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[dict]:
        """
        Выполняет диаризацию аудиофайла.

        Args:
            audio_path: Путь к WAV файлу.
            min_speakers: Минимальное ожидаемое число спикеров.
            max_speakers: Максимальное ожидаемое число спикеров.

        Returns:
            Список dict с ключами: speaker, start, end.
        """
        self._load_pipeline()

        logger.info("Запуск диаризации...")

        # Параметры
        params = {}
        if min_speakers is not None:
            params["min_speakers"] = min_speakers
        if max_speakers is not None:
            params["max_speakers"] = max_speakers

        # Запуск
        diarization = self._pipeline(audio_path, **params)

        # Парсим результаты
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end,
            })

        logger.info(
            f"Диаризация завершена: {len(segments)} сегментов, "
            f"спикеров: {len(set(s['speaker'] for s in segments))}"
        )

        return segments

def _apply_pyannote_patches() -> dict:
    """
    Патчит несовместимости pyannote 3.4 с huggingface_hub >= 1.0 и PyTorch >= 2.6.

    1. pyannote передаёт use_auth_token в hf_hub_download() — удаляем его.
    2. PyTorch >= 2.6 ставит weights_only=True — добавляем pyannote-классы в safe globals.
    """
    import sys
    import torch

    originals = {"modules": {}}

    # --- Fix #1: hf_hub_download use_auth_token ---
    from huggingface_hub import hf_hub_download as _real_download

    def _patched_download(*args, **kwargs):
        kwargs.pop("use_auth_token", None)
        return _real_download(*args, **kwargs)

    for name, module in list(sys.modules.items()):
        if module and name.startswith("pyannote") and hasattr(module, "hf_hub_download"):
            originals["modules"][name] = module.hf_hub_download
            module.hf_hub_download = _patched_download

    # --- Fix #2: torch.load weights_only=True ---
    safe_globals = []

    # TorchVersion
    try:
        from torch.torch_version import TorchVersion
        safe_globals.append(TorchVersion)
    except ImportError:
        pass

    # Pyannote classes used in checkpoints
    try:
        from pyannote.audio.core.task import Specifications
        safe_globals.append(Specifications)
    except ImportError:
        pass

    try:
        from pyannote.audio.core.task import Problem, Resolution
        safe_globals.extend([Problem, Resolution])
    except ImportError:
        pass

    if safe_globals:
        torch.serialization.add_safe_globals(safe_globals)

    return originals


def _restore_patches(originals: dict):
    """Восстанавливает оригинальные функции."""
    import sys

    for name, original_fn in originals["modules"].items():
        module = sys.modules.get(name)
        if module:
            module.hf_hub_download = original_fn
