import asyncio
import logging
import os
import time
from typing import Annotated, Any, Dict, List, Optional, Union

import telemetry
from auth import ADMIN_API_KEY, AUTH_DISABLED, JWT_SECRET, require_admin, verify_auth
from db import SessionLocal
from dotenv import load_dotenv
from errors import (
    UpstreamError,
    install_request_id_logging,
    new_request_id,
    request_id_var,
    upstream_error,
    upstream_error_handler,
)
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from memory_listing import list_page, serialize_admin
from memory_similar_pairs import find_similar_pairs
from models import RequestLog, User
from pydantic import BaseModel, Field, StrictInt
from rate_limit import limiter
from routers import api_keys as api_keys_router
from routers import auth as auth_router
from routers import entities as entities_router
from routers import requests as requests_router
from schemas import MessageResponse
from server_state import (
    get_current_config,
    get_memory_instance,
    initialize_state,
    set_session_factory,
    update_config,
)
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import func, select

from mem0.exceptions import ValidationError as Mem0ValidationError

load_dotenv()

install_request_id_logging()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - [%(request_id)s] %(message)s")

MIN_KEY_LENGTH = 16
SENSITIVE_CONFIG_KEYS = {
    "admin_api_key",
    "api_key",
    "authorization",
    "jwt_secret",
    "password",
    "password_hash",
    "secret",
    "token",
}
SKIPPED_REQUEST_LOG_PATHS = {"/api/health", "/docs", "/redoc", "/openapi.json"}
SKIPPED_REQUEST_LOG_PREFIXES = ("/requests",)

BUNDLED_LLM_PROVIDERS = ("openai", "anthropic", "gemini")
BUNDLED_EMBEDDER_PROVIDERS = ("openai", "gemini")


def _warn_if_unconfigured() -> None:
    """Pre-auth deployments upgrading into this build will 401 everywhere until
    an admin key or admin user exists. Surface the fix before the support tickets."""
    try:
        with SessionLocal() as session:
            if session.scalar(select(func.count(User.id))) > 0:
                return
    except Exception:
        return

    logging.warning(
        "\n%s\n"
        "  Auth is enabled by default and this server has no admin configured.\n"
        "  Protected endpoints will return 401 until you either:\n"
        "    1. Set ADMIN_API_KEY=<long-random-value>  (fastest, no client changes)\n"
        "    2. Register an admin at http://<host>:3000/setup\n"
        "    3. Set AUTH_DISABLED=true                 (local development only)\n"
        "  Docs: https://docs.mem0.ai/open-source/features/rest-api#authentication\n"
        "%s",
        "=" * 72,
        "=" * 72,
    )


if not AUTH_DISABLED and not JWT_SECRET:
    raise RuntimeError(
        "JWT_SECRET is required. Set it in .env (generate with `openssl rand -base64 48`) "
        "or set AUTH_DISABLED=true for local development only."
    )

if AUTH_DISABLED:
    logging.warning("AUTH_DISABLED is enabled. Protected endpoints are open for local development only.")
elif ADMIN_API_KEY and len(ADMIN_API_KEY) < MIN_KEY_LENGTH:
    logging.warning(
        "ADMIN_API_KEY is shorter than %d characters - consider using a longer key for production.",
        MIN_KEY_LENGTH,
    )
elif not ADMIN_API_KEY:
    _warn_if_unconfigured()

telemetry.log_status()

POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "postgres")
POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")
POSTGRES_DB = os.environ.get("POSTGRES_DB", "postgres")
POSTGRES_USER = os.environ.get("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "postgres")
POSTGRES_COLLECTION_NAME = os.environ.get("POSTGRES_COLLECTION_NAME", "memories")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
HISTORY_DB_PATH = os.environ.get("HISTORY_DB_PATH", "/app/history/history.db")
DEFAULT_LLM_MODEL = os.environ.get("MEM0_DEFAULT_LLM_MODEL", "gpt-6-luna")
DEFAULT_EMBEDDER_MODEL = os.environ.get("MEM0_DEFAULT_EMBEDDER_MODEL", "text-embedding-3-small")
EMBEDDER_API_KEY = os.environ.get("EMBEDDER_API_KEY", OPENAI_API_KEY)
EMBEDDER_BASE_URL = os.environ.get("EMBEDDER_BASE_URL")
EMBEDDER_EXTRA_CONFIG = {"openai_base_url": EMBEDDER_BASE_URL} if EMBEDDER_BASE_URL else {}

DEFAULT_CONFIG = {
    "version": "v1.1",
    "vector_store": {
        "provider": "pgvector",
        "config": {
            "host": POSTGRES_HOST,
            "port": int(POSTGRES_PORT),
            "dbname": POSTGRES_DB,
            "user": POSTGRES_USER,
            "password": POSTGRES_PASSWORD,
            "collection_name": POSTGRES_COLLECTION_NAME,
        },
    },
    "llm": {
        "provider": "openai",
        "config": {"api_key": OPENAI_API_KEY, "temperature": 0.2, "model": DEFAULT_LLM_MODEL},
    },
    "embedder": {"provider": "openai", "config": {"api_key": EMBEDDER_API_KEY, "model": DEFAULT_EMBEDDER_MODEL, **EMBEDDER_EXTRA_CONFIG}},
    "history_db_path": HISTORY_DB_PATH,
}


set_session_factory(SessionLocal)
initialize_state(DEFAULT_CONFIG)


app = FastAPI(
    title="Mem0 REST APIs",
    description=(
        "A REST API for managing and searching memories for your AI Agents and Apps.\n\n"
        "## Authentication\n"
        "Supports Bearer JWT tokens, per-user API keys via `X-API-Key` header, "
        "or the legacy `ADMIN_API_KEY` environment variable. Set `AUTH_DISABLED=true` for local development only."
    ),
    version="1.0.0",
    redirect_slashes=False,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_exception_handler(UpstreamError, upstream_error_handler)
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in DASHBOARD_URL.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(api_keys_router.router)
app.include_router(entities_router.router)
app.include_router(requests_router.router)


class Message(BaseModel):
    role: str = Field(..., description="Role of the message (user or assistant).")
    content: str = Field(..., description="Message content.")


class MemoryCreate(BaseModel):
    messages: List[Message] = Field(..., description="List of messages to store.")
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    expiration_date: Optional[str] = Field(None, description="Expiration date in YYYY-MM-DD format.")
    infer: Optional[bool] = Field(None, description="Whether to extract facts from messages. Defaults to True.")
    memory_type: Optional[str] = Field(None, description="Type of memory to store (e.g. 'core').")
    prompt: Optional[str] = Field(None, description="Custom prompt to use for fact extraction.")


class MemoryUpdate(BaseModel):
    text: Optional[str] = Field(None, description="New content to update the memory with.")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Metadata to update.")
    expiration_date: Optional[str] = Field(None, description="Expiration date in YYYY-MM-DD format, or null to clear.")


class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query.")
    user_id: Optional[str] = Field(None, description="Deprecated: pass inside `filters` instead.", deprecated=True)
    run_id: Optional[str] = Field(None, description="Deprecated: pass inside `filters` instead.", deprecated=True)
    agent_id: Optional[str] = Field(None, description="Deprecated: pass inside `filters` instead.", deprecated=True)
    filters: Optional[Dict[str, Any]] = None
    top_k: Optional[int] = Field(None, description="Maximum number of results to return.")
    threshold: Optional[float] = Field(None, description="Minimum similarity score for results.")
    explain: Optional[bool] = Field(None, description="Include score details for each search result.")
    show_expired: Optional[bool] = Field(None, description="Include expired memories.")


class GenerateInstructionsRequest(BaseModel):
    use_case: str = Field(..., description="Description of what the user will use Mem0 for.")


def _client_error(exc: Exception) -> HTTPException:
    """Map core validation / not-found errors to 4xx so clients can tell a bad
    request from an upstream outage. 'not found' is a 404, everything else a 400."""
    detail = str(exc)
    status_code = 404 if isinstance(exc, ValueError) and "not found" in detail.lower() else 400
    return HTTPException(status_code=status_code, detail=detail)


def _redact_config(value: Any, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {item_key: _redact_config(item_value, item_key) for item_key, item_value in value.items()}
    if isinstance(value, list):
        return [_redact_config(item_value, key) for item_value in value]
    if key is not None and key.lower() in SENSITIVE_CONFIG_KEYS:
        return "[redacted]" if value else value
    return value


def _validate_bundled_providers(config: Dict[str, Any]) -> None:
    llm = config.get("llm")
    if isinstance(llm, dict) and (provider := llm.get("provider")) and provider not in BUNDLED_LLM_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"LLM provider '{provider}' is not bundled in this image. "
                f"Bundled providers: {', '.join(BUNDLED_LLM_PROVIDERS)}. "
                "To use another provider, install its Python package, rebuild the container, "
                "and extend BUNDLED_LLM_PROVIDERS in server/main.py."
            ),
        )

    embedder = config.get("embedder")
    if (
        isinstance(embedder, dict)
        and (provider := embedder.get("provider"))
        and provider not in BUNDLED_EMBEDDER_PROVIDERS
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Embedder provider '{provider}' is not bundled in this image. "
                f"Bundled providers: {', '.join(BUNDLED_EMBEDDER_PROVIDERS)}. "
                "To use another provider, install its Python package, rebuild the container, "
                "and extend BUNDLED_EMBEDDER_PROVIDERS in server/main.py."
            ),
        )


def _should_log_request(request: Request) -> bool:
    if request.method == "OPTIONS":
        return False
    path = request.url.path
    if path in SKIPPED_REQUEST_LOG_PATHS:
        return False
    return not path.startswith(SKIPPED_REQUEST_LOG_PREFIXES)


def _persist_request_log(method: str, path: str, status_code: int, latency_ms: float, auth_type: str) -> None:
    session = SessionLocal()

    try:
        session.add(
            RequestLog(
                method=method,
                path=path,
                status_code=status_code,
                latency_ms=latency_ms,
                auth_type=auth_type,
            )
        )
        session.commit()
    except Exception:
        session.rollback()
        logging.exception("Failed to persist request log")
    finally:
        session.close()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request.state.auth_type = getattr(request.state, "auth_type", "none")
    rid = new_request_id()
    token = request_id_var.set(rid)
    start = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    except Exception:
        status_code = 500
        raise
    finally:
        request_id_var.reset(token)
        if _should_log_request(request):
            asyncio.get_running_loop().run_in_executor(
                None,
                _persist_request_log,
                request.method,
                request.url.path,
                status_code,
                round((time.perf_counter() - start) * 1000, 2),
                getattr(request.state, "auth_type", "none"),
            )


@app.get("/configure", summary="Get current Mem0 configuration")
def get_config(_auth=Depends(verify_auth)):
    return _redact_config(get_current_config())


@app.get("/configure/providers", summary="List bundled LLM and embedder providers")
def list_bundled_providers(_auth=Depends(verify_auth)):
    return {"llm": list(BUNDLED_LLM_PROVIDERS), "embedder": list(BUNDLED_EMBEDDER_PROVIDERS)}


@app.post("/configure", summary="Configure Mem0")
def set_config(config: Dict[str, Any], _auth=Depends(require_admin)):
    """Set memory configuration. Requires admin role."""
    _validate_bundled_providers(config)
    update_config(config)
    return {"message": "Configuration set successfully"}


@app.post("/generate-instructions", summary="Generate custom instructions from a use case")
def generate_instructions(req: GenerateInstructionsRequest, _auth=Depends(verify_auth)):
    """Generate custom instructions and a contextual test message tailored to a use case."""
    try:
        llm = get_memory_instance().llm
        prompt = (
            "You are configuring a memory system. Given the use case below, produce two things:\n"
            "1. INSTRUCTIONS: A short paragraph of custom instructions telling the memory extraction system "
            "what kinds of facts, preferences, and context to prioritize. Be specific to the use case.\n"
            "2. TEST_MESSAGE: A single realistic sentence a user in this use case would say, suitable for "
            "testing that the memory system works.\n\n"
            "Respond in exactly this format (no markdown, no extra text):\n"
            "INSTRUCTIONS: <your instructions>\n"
            f"TEST_MESSAGE: <your test message>\n\nUse case: {req.use_case}"
        )
        response = llm.generate_response([{"role": "user", "content": prompt}])
        instructions = response
        test_message = "I like to hike on weekends."
        if "INSTRUCTIONS:" in response and "TEST_MESSAGE:" in response:
            parts = response.split("TEST_MESSAGE:")
            instructions = parts[0].replace("INSTRUCTIONS:", "").strip()
            test_message = parts[1].strip()
        return {"custom_instructions": instructions, "test_message": test_message}
    except Exception:
        raise upstream_error()


@app.post("/memories", summary="Create memories")
def add_memory(memory_create: MemoryCreate, _auth=Depends(verify_auth)):
    """Store new memories."""
    if not any([memory_create.user_id, memory_create.agent_id, memory_create.run_id]):
        raise HTTPException(status_code=400, detail="At least one identifier (user_id, agent_id, run_id) is required.")

    params = {k: v for k, v in memory_create.model_dump().items() if v is not None and k != "messages"}
    try:
        response = get_memory_instance().add(messages=[m.model_dump() for m in memory_create.messages], **params)
        if response.get("results"):
            telemetry.log_dashboard_nudge_once(DASHBOARD_URL)
        return JSONResponse(content=response)
    except (ValueError, Mem0ValidationError) as e:
        raise _client_error(e)
    except Exception:
        raise upstream_error()


ALL_MEMORIES_LIMIT = 1000
MAX_MEMORIES_PAGE_SIZE = 500
DEFAULT_MEMORIES_PAGE_SIZE = 100


def _unwrap_rows(results: Any) -> List[Any]:
    if isinstance(results, list) and results and isinstance(results[0], list):
        return results[0]
    return results or []


class ListedMemory(BaseModel):
    id: str
    memory: Optional[str] = None
    user_id: Optional[str] = None
    run_id: Optional[str] = None
    agent_id: Optional[str] = None
    actor_id: Optional[str] = None
    role: Optional[str] = None
    attributed_to: Optional[str] = None
    hash: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    expiration_date: Optional[str] = None
    vector: Optional[List[float]] = Field(None, description="仅 include_vector=true 时返回。当前模型为 1536 维。")


class MemoryListResponse(BaseModel):
    results: List[ListedMemory]


class MemoryPage(MemoryListResponse):
    page: int = Field(ge=1, description="当前页码，从 1 开始。")
    page_size: int = Field(ge=1, le=MAX_MEMORIES_PAGE_SIZE, description="每页最多返回的记录数。")
    total: int = Field(ge=0, description="符合条件的记录总数，页码越界时仍返回总数。")
    has_next: bool = Field(description="是否还有下一页。")
    show_expired: bool = Field(description="本次查询是否包含过期记忆。")


_MEMORY_EXAMPLE = {
    "id": "00000000-0000-4000-8000-000000000001",
    "memory": "每周一生成库存报告。",
    "user_id": "demo-user",
    "metadata": {"merchantNo": "DEMO", "priority": 3},
}


@app.get(
    "/memories",
    summary="查询记忆列表（分页、元数据过滤、向量）",
    responses={
        200: {
            "model": Union[MemoryPage, MemoryListResponse],
            "description": "普通查询只返回 results。分页查询还返回页码、总数和下一页标记。",
            "content": {"application/json": {"examples": {
                "page": {
                    "summary": "分页查询",
                    "value": {
                        "results": [_MEMORY_EXAMPLE],
                        "page": 1, "page_size": 1, "total": 3, "has_next": True, "show_expired": False,
                    },
                },
                "legacy": {"summary": "普通查询", "value": {"results": [_MEMORY_EXAMPLE]}},
                "vector": {
                    "summary": "带向量的分页查询（示例只展示前 3 维）",
                    "value": {
                        "results": [{**_MEMORY_EXAMPLE, "vector": [0.012, -0.034, 0.056]}],
                        "page": 1, "page_size": 20, "total": 1, "has_next": False, "show_expired": False,
                    },
                },
            }}},
        },
        400: {"description": "过滤条件或实体标识无效，或在分页模式下使用了 top_k。"},
        401: {"description": "请在 Authorize 中提供有效的 Bearer 令牌或 X-API-Key。"},
        403: {"description": "不指定实体标识时，需管理员权限。"},
        502: {"description": "后端查询失败。"},
    },
)
def get_all_memories(
    request: Request,
    user_id: Annotated[Optional[str], Query(description="用户标识，例如 demo-user。")] = None,
    run_id: Annotated[Optional[str], Query(description="运行标识。与其他标识同时指定时须全部匹配。")] = None,
    agent_id: Annotated[Optional[str], Query(description="智能体标识。")] = None,
    top_k: Optional[int] = Query(
        None, ge=0, le=ALL_MEMORIES_LIMIT, description="普通查询的条数上限。有实体标识默认 20 条，否则默认 1000 条。",
    ),
    show_expired: bool = Query(False, description="指定实体时，设为 true 可包含过期记忆。管理员全量查询始终包含过期记忆。"),
    filters: Optional[str] = Query(
        None, description='填写 JSON 对象，例如 `{"merchantNo":"DEMO","priority":{"gte":2}}`。只填写 metadata 内的字段。',
    ),
    page: Optional[int] = Query(None, ge=1, description="页码，从 1 开始。分页模式默认第 1 页。"),
    page_size: Optional[int] = Query(
        None, ge=1, le=MAX_MEMORIES_PAGE_SIZE, description="每页 1 到 500 条，分页模式默认 100 条。",
    ),
    include_vector: bool = Query(False, description="设为 true 时返回当前页的存储向量。默认省略 vector 字段。"),
    _auth=Depends(verify_auth),
):
    """指定 `user_id`、`run_id` 或 `agent_id` 查询记忆。启用认证时，仅管理员可省略全部标识。

    **普通查询**：不传分页和过滤参数，默认不返回向量。可用 `top_k` 限制条数。

    **分页查询**：传入 `page`、`page_size`、`filters` 中任一参数，或设置 `include_vector=true`。
    不要同时传 `top_k`，否则返回 400。先按创建时间降序排列，时间相同时按 ID 升序排列。
    `has_next=true` 时将 `page` 加 1。超出末页时 `results` 为空。

    **按元数据过滤**：在 Try it out 中直接填写 JSON。自行拼接 URL 时，对 `filters` 的值进行 URL 编码。
    多个字段同时匹配。实体标识单独填写，不要放入 `filters`。

    - 精确匹配：`{"merchantNo":"DEMO"}`
    - 多值匹配：`{"submissionId":{"in":[101,102]}}`
    - 数值范围：`{"priority":{"gte":2,"lt":5}}`
    - 还支持 `eq`、`ne`、`nin`、`gt`、`lte`、`contains`、`icontains` 和 `"*"`（字段存在）。
    - 用 `$and`、`$or`、`$not` 组合条件。示例：`{"$or":[{"tag":"A"},{"tag":"B"}]}`。

    **示例**：`GET /memories?user_id=demo-user&page=1&page_size=20&include_vector=true`
    """
    try:
        scope = {k: v for k, v in {"user_id": user_id, "run_id": run_id, "agent_id": agent_id}.items() if v}
        # SDK list treats '*' as key existence. Never let an entity become a wildcard.
        if any(value.strip() == "*" for value in scope.values()):
            raise HTTPException(400, "A literal entity identifier is required.")
        if not scope:
            auth_type = getattr(request.state, "auth_type", "none")
            if getattr(_auth, "role", None) != "admin" and auth_type not in {"admin_api_key", "disabled"}:
                raise HTTPException(status_code=403, detail="Admin role required to list all memories.")
        if page is not None or page_size is not None or filters is not None or include_vector:
            if top_k is not None:
                raise HTTPException(status_code=400, detail="Use page_size instead of top_k for paged requests.")
            return list_page(
                get_memory_instance().vector_store,
                scope,
                filters,
                page or 1,
                page_size or DEFAULT_MEMORIES_PAGE_SIZE,
                include_vector,
                show_expired,
            )
        if not scope:
            limit = top_k if top_k is not None else ALL_MEMORIES_LIMIT
            rows = _unwrap_rows(get_memory_instance().vector_store.list(top_k=limit))
            return {"results": [serialize_admin(row.id, row.payload or {}) for row in rows]}
        params = {"filters": scope, "show_expired": show_expired}
        if top_k is not None:
            params["top_k"] = top_k
        return get_memory_instance().get_all(**params)
    except HTTPException:
        raise
    except Exception:
        raise upstream_error()


class SimilarPairsRequest(BaseModel):
    merchantNo: str = Field(..., description="商户号。")
    userId: Optional[str] = Field(None, description="可选，按 payload.user_id 过滤。")
    seedSubmissionIds: Optional[List[StrictInt]] = Field(
        None, description="不传则游标分页扫描全库；空数组直接返回空结果；非空则定向计算这些种子。")
    afterSubmissionId: int = Field(0, ge=0, le=2**63 - 1, description="游标分页起点，仅返回更大的 submissionId。")
    seedPageSize: int = Field(500, ge=1, le=1000, description="游标分页每批种子数。")
    topK: int = Field(8, ge=1, le=20, description="每个种子最多返回的相似邻居数。")
    minScore: float = Field(0.85, description="最低相似度阈值。")
    layers: Optional[List[str]] = Field(None, description="可选，按 payload.layer 过滤。")
    showExpired: bool = Field(False, description="是否包含过期记忆。")


@app.post("/memories/similar-pairs", summary="查询相似记忆对（只读，仅返回 ID 与相似度）")
def similar_pairs(request: Request, req: SimilarPairsRequest, _auth=Depends(verify_auth)):
    """按商户号计算相似 submissionId 对，只返回 ID 与相似度，不返回正文或 payload。

    **游标分页**：不传 `seedSubmissionIds`，按 `afterSubmissionId` 递增扫描全库种子。
    **定向模式**：传入非空 `seedSubmissionIds` 只计算指定种子；显式空数组直接返回空结果。
    """
    auth_type = getattr(request.state, "auth_type", "none")
    if getattr(_auth, "role", None) != "admin" and auth_type not in {"admin_api_key", "disabled"}:
        raise HTTPException(status_code=403, detail="Admin role required to list all memories.")
    try:
        return find_similar_pairs(
            get_memory_instance().vector_store,
            merchant_no=req.merchantNo,
            user_id=req.userId,
            seed_submission_ids=req.seedSubmissionIds,
            after_submission_id=req.afterSubmissionId,
            seed_page_size=req.seedPageSize,
            top_k=req.topK,
            min_score=req.minScore,
            layers=req.layers,
            show_expired=req.showExpired,
        )
    except HTTPException:
        raise
    except Exception:
        raise upstream_error()


@app.get("/memories/{memory_id}", summary="Get a memory")
def get_memory(memory_id: str, _auth=Depends(verify_auth)):
    """Retrieve a specific memory by ID."""
    try:
        return get_memory_instance().get(memory_id)
    except Exception:
        raise upstream_error()


@app.post("/search", summary="Search memories")
def search_memories(search_req: SearchRequest, _auth=Depends(verify_auth)):
    """Search for memories based on a query."""
    try:
        filters = search_req.filters or {}
        deprecated_keys = []
        for entity_key in ("user_id", "agent_id", "run_id"):
            entity_val = getattr(search_req, entity_key, None)
            if entity_val:
                filters[entity_key] = entity_val
                deprecated_keys.append(entity_key)
        if deprecated_keys:
            logging.warning(
                "Top-level %s in /search is deprecated. Use filters={%s} instead.",
                ", ".join(deprecated_keys),
                ", ".join(f'"{k}": "..."' for k in deprecated_keys),
            )
        params = {}
        if search_req.top_k is not None:
            params["top_k"] = search_req.top_k
        if search_req.threshold is not None:
            params["threshold"] = search_req.threshold
        if search_req.explain is not None:
            params["explain"] = search_req.explain
        if search_req.show_expired is not None:
            params["show_expired"] = search_req.show_expired
        return get_memory_instance().search(query=search_req.query, filters=filters, **params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception:
        raise upstream_error()


@app.put("/memories/{memory_id}", summary="Update a memory")
def update_memory(memory_id: str, updated_memory: MemoryUpdate, _auth=Depends(verify_auth)):
    """Update an existing memory."""
    try:
        fields_set = getattr(updated_memory, "model_fields_set", getattr(updated_memory, "__fields_set__", set()))
        params = {"memory_id": memory_id}
        if "text" in fields_set:
            params["data"] = updated_memory.text
        if "metadata" in fields_set:
            params["metadata"] = updated_memory.metadata
        if "expiration_date" in fields_set:
            params["expiration_date"] = updated_memory.expiration_date
        return get_memory_instance().update(**params)
    except (ValueError, Mem0ValidationError) as e:
        raise _client_error(e)
    except Exception:
        raise upstream_error()


@app.get("/memories/{memory_id}/history", summary="Get memory history")
def memory_history(memory_id: str, _auth=Depends(verify_auth)):
    """Retrieve memory history."""
    try:
        return get_memory_instance().history(memory_id=memory_id)
    except Exception:
        raise upstream_error()


@app.delete("/memories/{memory_id}", summary="Delete a memory", response_model=MessageResponse)
def delete_memory(memory_id: str, _auth=Depends(verify_auth)):
    """Delete a specific memory by ID."""
    try:
        get_memory_instance().delete(memory_id=memory_id)
        return MessageResponse(message="Memory deleted successfully")
    except (ValueError, Mem0ValidationError) as e:
        raise _client_error(e)
    except Exception:
        raise upstream_error()


@app.delete("/memories", summary="Delete all memories", response_model=MessageResponse)
def delete_all_memories(
    user_id: Optional[str] = None,
    run_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    _auth=Depends(require_admin),
):
    """Delete all memories for a given identifier. Requires admin role."""
    if not any([user_id, run_id, agent_id]):
        raise HTTPException(status_code=400, detail="At least one identifier is required.")
    try:
        params = {
            k: v for k, v in {"user_id": user_id, "run_id": run_id, "agent_id": agent_id}.items() if v
        }
        get_memory_instance().delete_all(**params)
        return MessageResponse(message="All relevant memories deleted")
    except Exception:
        raise upstream_error()


@app.post("/reset", summary="Reset all memories")
def reset_memory(_auth=Depends(require_admin)):
    """Completely reset stored memories. Requires admin role."""
    try:
        get_memory_instance().reset()
        return {"message": "All memories reset"}
    except Exception:
        raise upstream_error()


@app.get("/", summary="Redirect to the OpenAPI documentation", include_in_schema=False)
def home():
    """Redirect to the OpenAPI documentation."""
    return RedirectResponse(url="/docs")
