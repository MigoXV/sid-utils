from __future__ import annotations

from pathlib import Path
from typing import List

import librosa
import numpy as np


def load_wav_16k_mono(path: Path) -> np.ndarray:
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    if sr != 16000:
        raise ValueError(f"expected 16k after resample, got sr={sr}")
    return y.astype(np.float32)


def audio_from_input(audio_input) -> np.ndarray:
    if audio_input is None:
        raise ValueError("音频不能为空")

    if isinstance(audio_input, (str, Path)):
        return load_wav_16k_mono(Path(audio_input))

    if isinstance(audio_input, (list, tuple)) and len(audio_input) == 2:
        sr, data = audio_input
        if data is None:
            raise ValueError("音频为空")
        audio = np.asarray(data, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return audio.astype(np.float32)

    raise ValueError("无法解析音频输入")


def normalize_output_fields(text: str) -> List[str]:
    fields = [field.strip() for field in text.split(",") if field.strip()]
    return fields or ["entity_name"]
