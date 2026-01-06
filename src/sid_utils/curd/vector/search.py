from typing import Any, Dict, Iterable, List, Optional, Sequence

import requests

from sid_utils.models.models import SearchResponse


def _normalize_vectors(vectors: Iterable[Sequence[float]]) -> List[List[float]]:
    normalized: List[List[float]] = []
    for vector in vectors:
        if hasattr(vector, "tolist"):
            normalized.append(vector.tolist())
        else:
            normalized.append(list(vector))
    return normalized


def search_vectors(
    collection_name: str,
    query_vectors: Iterable[Sequence[float]],
    base_url: str,
    database: str = "default",
    token: Optional[str] = None,
    anns_field: str = "embedding",
    limit: int = 5,
    output_fields: Optional[List[str]] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    在指定集合中搜索相似向量。

    参数设计参考 `insert_entities`，请求结构与 Milvus REST API 保持一致。
    """
    url = f"{base_url}/v2/vectordb/entities/search"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    if output_fields is None:
        output_fields = ["entity_name"]

    payload = {
        "dbName": database,
        "collectionName": collection_name,
        "data": _normalize_vectors(query_vectors),
        "annsField": anns_field,
        "limit": limit,
        "outputFields": output_fields,
    }

    response = requests.post(
        url,
        json=payload,
        headers=headers,
        timeout=timeout,
    )

    try:
        result = response.json()
    except Exception:
        response.raise_for_status()
        raise

    if response.status_code != 200:
        raise RuntimeError(f"向量搜索失败: {result}")

    try:
        SearchResponse.model_validate(result)
    except Exception:
        pass

    return result
