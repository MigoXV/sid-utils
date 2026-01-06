from typing import Optional

import requests


def create_collection(
    collection_name: str,
    dim: int,
    base_url: str,
    database: str = "default",
    token: Optional[str] = None,
    description: str = "",
    timeout: int = 30,
) -> dict:
    url = f"{base_url}/v2/vectordb/collections/create"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = {
        "dbName": database,
        "collectionName": collection_name,
        "description": description,
        "schema": {
            "autoID": True,
            "enableDynamicField": False,
            "fields": [
                {
                    "fieldName": "id",
                    "dataType": "Int64",
                    "isPrimary": True,
                },
                {
                    "fieldName": "embedding",
                    "dataType": "FloatVector",
                    "elementTypeParams": {"dim": dim},
                },
                {
                    "fieldName": "entity_name",
                    "dataType": "VarChar",
                    "elementTypeParams": {"max_length": 256},
                },
                {
                    "fieldName": "entity_type",
                    "dataType": "Int8",
                },
            ],
        },
        "indexParams": [
            {
                "metricType": "IP",
                "fieldName": "embedding",
                "params": {
                    "index_type": "FLAT",
                },
            }
        ],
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
        raise RuntimeError(f"创建集合失败: {result}")
    return result
