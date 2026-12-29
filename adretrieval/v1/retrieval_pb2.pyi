from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RetrieveRequest(_message.Message):
    __slots__ = ("query", "k", "exact")
    QUERY_FIELD_NUMBER: _ClassVar[int]
    K_FIELD_NUMBER: _ClassVar[int]
    EXACT_FIELD_NUMBER: _ClassVar[int]
    query: str
    k: int
    exact: bool
    def __init__(self, query: _Optional[str] = ..., k: _Optional[int] = ..., exact: _Optional[bool] = ...) -> None: ...

class Hit(_message.Message):
    __slots__ = ("ad_id", "row", "score", "bid_cpm_usd", "category", "advertiser_id")
    AD_ID_FIELD_NUMBER: _ClassVar[int]
    ROW_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    BID_CPM_USD_FIELD_NUMBER: _ClassVar[int]
    CATEGORY_FIELD_NUMBER: _ClassVar[int]
    ADVERTISER_ID_FIELD_NUMBER: _ClassVar[int]
    ad_id: str
    row: int
    score: float
    bid_cpm_usd: float
    category: str
    advertiser_id: str
    def __init__(self, ad_id: _Optional[str] = ..., row: _Optional[int] = ..., score: _Optional[float] = ..., bid_cpm_usd: _Optional[float] = ..., category: _Optional[str] = ..., advertiser_id: _Optional[str] = ...) -> None: ...

class RetrieveResponse(_message.Message):
    __slots__ = ("hits", "bundle_version", "embed_us", "search_us", "total_us")
    HITS_FIELD_NUMBER: _ClassVar[int]
    BUNDLE_VERSION_FIELD_NUMBER: _ClassVar[int]
    EMBED_US_FIELD_NUMBER: _ClassVar[int]
    SEARCH_US_FIELD_NUMBER: _ClassVar[int]
    TOTAL_US_FIELD_NUMBER: _ClassVar[int]
    hits: _containers.RepeatedCompositeFieldContainer[Hit]
    bundle_version: str
    embed_us: int
    search_us: int
    total_us: int
    def __init__(self, hits: _Optional[_Iterable[_Union[Hit, _Mapping]]] = ..., bundle_version: _Optional[str] = ..., embed_us: _Optional[int] = ..., search_us: _Optional[int] = ..., total_us: _Optional[int] = ...) -> None: ...

class RetrieveBatchRequest(_message.Message):
    __slots__ = ("queries", "exact")
    QUERIES_FIELD_NUMBER: _ClassVar[int]
    EXACT_FIELD_NUMBER: _ClassVar[int]
    queries: _containers.RepeatedCompositeFieldContainer[BatchQuery]
    exact: bool
    def __init__(self, queries: _Optional[_Iterable[_Union[BatchQuery, _Mapping]]] = ..., exact: _Optional[bool] = ...) -> None: ...

class BatchQuery(_message.Message):
    __slots__ = ("request_id", "query", "k")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    K_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    query: str
    k: int
    def __init__(self, request_id: _Optional[str] = ..., query: _Optional[str] = ..., k: _Optional[int] = ...) -> None: ...

class RetrieveBatchResponse(_message.Message):
    __slots__ = ("results", "bundle_version", "embed_us", "search_us", "total_us")
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    BUNDLE_VERSION_FIELD_NUMBER: _ClassVar[int]
    EMBED_US_FIELD_NUMBER: _ClassVar[int]
    SEARCH_US_FIELD_NUMBER: _ClassVar[int]
    TOTAL_US_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[QueryResult]
    bundle_version: str
    embed_us: int
    search_us: int
    total_us: int
    def __init__(self, results: _Optional[_Iterable[_Union[QueryResult, _Mapping]]] = ..., bundle_version: _Optional[str] = ..., embed_us: _Optional[int] = ..., search_us: _Optional[int] = ..., total_us: _Optional[int] = ...) -> None: ...

class QueryResult(_message.Message):
    __slots__ = ("request_id", "hits", "error")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    HITS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    hits: _containers.RepeatedCompositeFieldContainer[Hit]
    error: QueryError
    def __init__(self, request_id: _Optional[str] = ..., hits: _Optional[_Iterable[_Union[Hit, _Mapping]]] = ..., error: _Optional[_Union[QueryError, _Mapping]] = ...) -> None: ...

class QueryError(_message.Message):
    __slots__ = ("code", "message")
    class Code(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        CODE_UNSPECIFIED: _ClassVar[QueryError.Code]
        EMPTY_QUERY: _ClassVar[QueryError.Code]
        TOO_MANY_TOKENS: _ClassVar[QueryError.Code]
        INVALID_K: _ClassVar[QueryError.Code]
    CODE_UNSPECIFIED: QueryError.Code
    EMPTY_QUERY: QueryError.Code
    TOO_MANY_TOKENS: QueryError.Code
    INVALID_K: QueryError.Code
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    code: QueryError.Code
    message: str
    def __init__(self, code: _Optional[_Union[QueryError.Code, str]] = ..., message: _Optional[str] = ...) -> None: ...

class GetInfoRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetInfoResponse(_message.Message):
    __slots__ = ("bundle_version", "model_name", "model_revision", "dim", "ad_count", "index_kind", "hnsw_m", "hnsw_ef_construction", "hnsw_ef_search_default", "max_batch_size")
    BUNDLE_VERSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    DIM_FIELD_NUMBER: _ClassVar[int]
    AD_COUNT_FIELD_NUMBER: _ClassVar[int]
    INDEX_KIND_FIELD_NUMBER: _ClassVar[int]
    HNSW_M_FIELD_NUMBER: _ClassVar[int]
    HNSW_EF_CONSTRUCTION_FIELD_NUMBER: _ClassVar[int]
    HNSW_EF_SEARCH_DEFAULT_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    bundle_version: str
    model_name: str
    model_revision: str
    dim: int
    ad_count: int
    index_kind: str
    hnsw_m: int
    hnsw_ef_construction: int
    hnsw_ef_search_default: int
    max_batch_size: int
    def __init__(self, bundle_version: _Optional[str] = ..., model_name: _Optional[str] = ..., model_revision: _Optional[str] = ..., dim: _Optional[int] = ..., ad_count: _Optional[int] = ..., index_kind: _Optional[str] = ..., hnsw_m: _Optional[int] = ..., hnsw_ef_construction: _Optional[int] = ..., hnsw_ef_search_default: _Optional[int] = ..., max_batch_size: _Optional[int] = ...) -> None: ...

class GetAdsRequest(_message.Message):
    __slots__ = ("ad_ids", "bundle_version")
    AD_IDS_FIELD_NUMBER: _ClassVar[int]
    BUNDLE_VERSION_FIELD_NUMBER: _ClassVar[int]
    ad_ids: _containers.RepeatedScalarFieldContainer[str]
    bundle_version: str
    def __init__(self, ad_ids: _Optional[_Iterable[str]] = ..., bundle_version: _Optional[str] = ...) -> None: ...

class AdText(_message.Message):
    __slots__ = ("ad_id", "headline", "description")
    AD_ID_FIELD_NUMBER: _ClassVar[int]
    HEADLINE_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    ad_id: str
    headline: str
    description: str
    def __init__(self, ad_id: _Optional[str] = ..., headline: _Optional[str] = ..., description: _Optional[str] = ...) -> None: ...

class GetAdsResponse(_message.Message):
    __slots__ = ("ads", "bundle_version")
    ADS_FIELD_NUMBER: _ClassVar[int]
    BUNDLE_VERSION_FIELD_NUMBER: _ClassVar[int]
    ads: _containers.RepeatedCompositeFieldContainer[AdText]
    bundle_version: str
    def __init__(self, ads: _Optional[_Iterable[_Union[AdText, _Mapping]]] = ..., bundle_version: _Optional[str] = ...) -> None: ...
