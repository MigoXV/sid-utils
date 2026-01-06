from typing import Any, Dict, Iterable, List, Optional

import requests

from sid_utils.models.models import InsertEntity, InsertResponse


def _normalize_entities(entities: Iterable[InsertEntity]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for entity in entities:
        normalized.append(entity.model_dump(exclude_none=True))
    return normalized


def insert_entities(
    collection_name: str,
    entities: Iterable[InsertEntity],
    base_url: str,
    database: str = "default",
    token: Optional[str] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    向指定集合插入实体数据。

    参数设计参考 `create_collection`，请求/响应结构使用 models 中的 Insert* 模型。
    """
    url = f"{base_url}/v2/vectordb/entities/insert"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "dbName": database,
        "collectionName": collection_name,
        "data": _normalize_entities(entities),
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
        raise RuntimeError(f"插入实体失败: {result}")

    # 尝试通过模型校验响应结构，但不强制要求成功以保持兼容性
    try:
        InsertResponse.model_validate(result)
    except Exception:
        pass

    return result
