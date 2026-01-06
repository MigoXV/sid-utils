from __future__ import annotations

import os
from pathlib import Path

import dotenv
import librosa
import numpy as np

from sid_utils.curd.vector.insert import insert_entities
from sid_utils.inferencers.sid import Inferencer
from sid_utils.models.models import InsertEntity


dotenv.load_dotenv()


def load_wav_16k_mono(path: Path) -> np.ndarray:
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    if sr != 16000:
        raise ValueError(f"expected 16k after resample, got sr={sr}")
    return y.astype(np.float32)


def main() -> int:
    base_url = os.getenv("MILVUS_BASE_URL")
    database = os.getenv("MILVUS_DATABASE", "default")
    token = os.getenv("MILVUS_TOKEN")
    collection_name = os.getenv("MILVUS_COLLECTION", "test01")

    if not base_url:
        raise RuntimeError("MILVUS_BASE_URL 未设置")

    target = os.getenv("TARGET")
    if not target:
        raise RuntimeError("TARGET 未设置")

    vad_alg = os.getenv("VAD_ALG", "")
    sid_alg = os.getenv("SID_ALG", "")

    repo_root = Path(__file__).resolve().parents[2]
    audio_dir = repo_root / "data-bin/test_sid"
    wav_files = sorted(audio_dir.glob("*.wav"))

    if not wav_files:
        raise RuntimeError(f"未在 {audio_dir} 找到任何 wav 文件")

    infer = Inferencer(grpc_server_address=target, vad_alg=vad_alg, sid_alg=sid_alg)

    entities: list[InsertEntity] = []
    for wav_path in wav_files:
        audio = load_wav_16k_mono(wav_path)
        feat = infer.feature(audio)
        entities.append(InsertEntity(embedding=feat, name=wav_path.stem))

    result = insert_entities(
        collection_name=collection_name,
        entities=entities,
        base_url=base_url,
        database=database,
        token=token,
    )

    print(f"成功插入 {len(entities)} 条音频向量")
    print(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
