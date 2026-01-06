from __future__ import annotations

import os
from pathlib import Path

import dotenv
import librosa
import numpy as np

from sid_utils.curd.vector.search import search_vectors
from sid_utils.inferencers.sid import Inferencer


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
    anns_field = os.getenv("MILVUS_ANNS_FIELD", "embedding")
    output_fields = os.getenv("MILVUS_OUTPUT_FIELDS", "entity_name")

    target = os.getenv("TARGET")
    vad_alg = os.getenv("VAD_ALG", "")
    sid_alg = os.getenv("SID_ALG", "")

    if not base_url:
        raise RuntimeError("MILVUS_BASE_URL 未设置")
    if not target:
        raise RuntimeError("TARGET 未设置")

    output_fields_list = [field for field in output_fields.split(",") if field]

    repo_root = Path(__file__).resolve().parents[2]
    wav1 = repo_root / "data-bin/test_sid/speaker1_b_cn_16k.wav"
    wav2 = repo_root / "data-bin/test_sid/speaker2_a_cn_16k.wav"

    audio1 = load_wav_16k_mono(wav1)
    audio2 = load_wav_16k_mono(wav2)

    infer = Inferencer(grpc_server_address=target, vad_alg=vad_alg, sid_alg=sid_alg)

    feat1 = infer.feature(audio1)
    feat2 = infer.feature(audio2)

    print("=" * 60)
    print(f"查询 {wav1.name} 的相似向量:")
    print("=" * 60)
    results1 = search_vectors(
        collection_name=collection_name,
        query_vectors=[feat1],
        base_url=base_url,
        database=database,
        token=token,
        anns_field=anns_field,
        limit=3,
        output_fields=output_fields_list,
    )
    print("搜索结果:")
    print(results1)

    print("\n" + "=" * 60)
    print(f"查询 {wav2.name} 的相似向量:")
    print("=" * 60)
    results2 = search_vectors(
        collection_name=collection_name,
        query_vectors=[feat2],
        base_url=base_url,
        database=database,
        token=token,
        anns_field=anns_field,
        limit=3,
        output_fields=output_fields_list,
    )
    print("搜索结果:")
    print(results2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
