from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class UiDefaults:
    base_url: str
    database: str
    token: str
    collection_name: str
    sid_addr: str
    vad_alg: str
    sid_alg: str
    anns_field: str
    output_fields: str
    limit: int
    dim: int

    @staticmethod
    def from_env(
        base_url: Optional[str] = None,
        database: Optional[str] = None,
        token: Optional[str] = None,
        collection_name: Optional[str] = None,
        sid_addr: Optional[str] = None,
        vad_alg: Optional[str] = None,
        sid_alg: Optional[str] = None,
        anns_field: Optional[str] = None,
        output_fields: Optional[str] = None,
        limit: Optional[int] = None,
        dim: Optional[int] = None,
    ) -> "UiDefaults":
        return UiDefaults(
            base_url=base_url if base_url is not None else os.getenv("MILVUS_BASE_URL", ""),
            database=database if database is not None else os.getenv("MILVUS_DATABASE", "default"),
            token=token if token is not None else os.getenv("MILVUS_TOKEN", ""),
            collection_name=collection_name
            if collection_name is not None
            else os.getenv("MILVUS_COLLECTION", "test01"),
            sid_addr=sid_addr if sid_addr is not None else os.getenv("SID_ADDR", ""),
            vad_alg=vad_alg if vad_alg is not None else os.getenv("VAD_ALG", ""),
            sid_alg=sid_alg if sid_alg is not None else os.getenv("SID_ALG", ""),
            anns_field=anns_field if anns_field is not None else os.getenv("MILVUS_ANNS_FIELD", "embedding"),
            output_fields=output_fields
            if output_fields is not None
            else os.getenv("MILVUS_OUTPUT_FIELDS", "entity_name"),
            limit=limit if limit is not None else int(os.getenv("MILVUS_LIMIT", "5")),
            dim=dim if dim is not None else int(os.getenv("MILVUS_DIM", "192")),
        )
