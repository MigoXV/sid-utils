"""
Milvus REST API 的 Pydantic 模型定义

提供类型安全的请求和响应模型，替代字典操作，减少错误并提供更好的 IDE 支持。
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

# ============================================================================
# 基础模型
# ============================================================================


class BaseRequest(BaseModel):
    """Milvus 请求的基础模型"""

    db_name: str = Field(..., alias="dbName", description="数据库名称")
    collection_name: str = Field(..., alias="collectionName", description="集合名称")

    model_config = {"populate_by_name": True}


class BaseResponse(BaseModel):
    """Milvus 响应的基础模型"""

    code: int = Field(..., description="响应状态码")
    message: Optional[str] = Field(None, description="错误消息（如果有）")

    model_config = {"populate_by_name": True}


# ============================================================================
# 搜索相关模型
# ============================================================================


class SearchParamsDetail(BaseModel):
    """搜索参数详情"""

    radius: Optional[float] = Field(None, description="搜索半径阈值，用于范围搜索")
    range_filter: Optional[float] = Field(None, description="范围过滤器")
    ef: Optional[int] = Field(None, description="HNSW 算法参数")
    nprobe: Optional[int] = Field(None, description="IVF 算法参数")

    model_config = {"populate_by_name": True, "extra": "allow"}


class SearchParams(BaseModel):
    """搜索参数配置"""

    metric_type: str = Field(
        ..., alias="metricType", description='距离度量类型，如 "COSINE", "L2", "IP"'
    )
    params: Optional[SearchParamsDetail] = Field(None, description="算法特定的搜索参数")

    model_config = {"populate_by_name": True}


class SearchRequest(BaseRequest):
    """向量搜索请求"""

    data: List[List[float]] = Field(
        ..., description="查询向量列表，每个向量是浮点数列表"
    )
    anns_field: str = Field(
        ..., alias="annsField", description='向量字段名称，如 "campplus_embedding"'
    )
    limit: int = Field(..., description="返回结果数量上限")
    output_fields: Optional[List[str]] = Field(
        None, alias="outputFields", description='要返回的字段列表，如 ["name"]'
    )
    search_params: Optional[SearchParams] = Field(
        None, alias="searchParams", description="搜索参数"
    )

    model_config = {"populate_by_name": True}


class SearchResultEntity(BaseModel):
    """搜索结果实体"""

    id: Union[int, str] = Field(..., description="实体 ID")
    distance: float = Field(..., description="相似度距离")

    model_config = {"populate_by_name": True, "extra": "allow"}

    def __getitem__(self, key: str) -> Any:
        """支持字典式访问，方便访问动态字段"""
        return getattr(self, key, None)


class SearchResponse(BaseResponse):
    """向量搜索响应"""

    data: List[SearchResultEntity] = Field(..., description="搜索结果列表")

    model_config = {"populate_by_name": True}


# ============================================================================
# 插入相关模型
# ============================================================================


class InsertEntity(BaseModel):
    """插入实体，字段格式固定"""

    embedding: List[float] = Field(..., description="向量字段")
    entity_name: str = Field(..., description="实体名称")
    entity_type: int = Field(0, description="实体类型")
    id: Optional[Union[int, str]] = Field(None, description="可选主键")

    def __init__(self, **data):
        """初始化实体，自动处理向量字段转换"""
        if "name" in data and "entity_name" not in data:
            data["entity_name"] = data.pop("name")
        # 将 numpy 数组转换为列表
        for key, value in data.items():
            if hasattr(value, "tolist"):
                data[key] = value.tolist()
        super().__init__(**data)


class InsertRequest(BaseModel):
    """实体插入请求"""

    dbName: str = Field(..., description="数据库名称")
    collectionName: str = Field(..., description="集合名称")
    data: List[Dict[str, Any]] = Field(..., description="要插入的实体列表")


class InsertResponseData(BaseModel):
    """插入响应数据"""

    insertCount: int = Field(..., description="成功插入的实体数量")
    insertIds: List[Union[int, str]] = Field(..., description="插入的实体 ID 列表")


class InsertResponse(BaseResponse):
    """实体插入响应"""

    data: InsertResponseData = Field(..., description="插入结果数据")

    model_config = {"populate_by_name": True}


# ============================================================================
# 查询相关模型
# ============================================================================


class QueryRequest(BaseRequest):
    """实体查询请求（基于标量字段）"""

    output_fields: List[str] = Field(
        ..., alias="outputFields", description='要返回的字段列表，如 ["name"]'
    )
    limit: Optional[int] = Field(None, description="返回结果数量限制")
    filter: Optional[str] = Field(None, description="标量字段过滤表达式")
    offset: Optional[int] = Field(None, description="结果偏移量")

    model_config = {"populate_by_name": True}


class QueryResultEntity(BaseModel):
    """查询结果实体"""

    id: Union[int, str] = Field(..., description="实体 ID")

    model_config = {"populate_by_name": True, "extra": "allow"}

    def __getitem__(self, key: str) -> Any:
        """支持字典式访问，方便访问动态字段"""
        return getattr(self, key, None)


class QueryResponse(BaseResponse):
    """实体查询响应"""

    data: List[QueryResultEntity] = Field(..., description="查询结果列表")

    model_config = {"populate_by_name": True}


# ============================================================================
# 数据库相关模型
# ============================================================================


class DatabaseListRequest(BaseModel):
    """数据库列表请求"""

    model_config = {"populate_by_name": True}


class DatabaseListResponse(BaseResponse):
    """数据库列表响应"""

    data: List[str] = Field(..., description="数据库名称列表")

    model_config = {"populate_by_name": True}
