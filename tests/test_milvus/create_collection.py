import os
from pathlib import Path

from dotenv import load_dotenv

from sid_utils.curd.collection.create import create_collection

load_dotenv()


if __name__ == "__main__":
    base_url = os.getenv("MILVUS_BASE_URL")
    database = os.getenv("MILVUS_DATABASE", "default")
    token = os.getenv("MILVUS_TOKEN")

    if not base_url:
        raise RuntimeError("MILVUS_BASE_URL 未设置")

    result = create_collection(
        collection_name="test01",
        dim=192,
        base_url=base_url,
        database=database,
        token=token,
        description="example collection created via function",
    )

    print("集合创建成功")
    print(result)
