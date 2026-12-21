"""Read-only similar memory pair lookup for the server's psycopg 3 pgvector store."""

import math
from datetime import datetime, timezone
from typing import Any, List, Optional

from fastapi import HTTPException
from psycopg import sql

_MAX_SEED_IDS = 1000
_MAX_BIGINT = 2**63 - 1
_SCORE_ONE_THRESHOLD = 0.999999
_STATEMENT_TIMEOUT = "30s"

_VISIBLE_TEMPLATE = """CASE WHEN {p}->>'expiration_date' ~ '^([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})$'
                  AND pg_input_is_valid({p}->>'expiration_date', 'date')
             THEN ({p}->>'expiration_date')::date >= %s ELSE TRUE END"""
_SUB_ID_TEMPLATE = (
    "CASE WHEN {c}->>'submissionId' ~ '^[1-9][0-9]*$' "
    "AND pg_input_is_valid({c}->>'submissionId', 'bigint') "
    "THEN ({c}->>'submissionId')::bigint END"
)


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise HTTPException(400, f"{field} must be a non-empty string without whitespace.")
    cleaned = value.strip()
    if not cleaned or "\x00" in cleaned or any(ch.isspace() for ch in cleaned):
        raise HTTPException(400, f"{field} must be a non-empty string without whitespace.")
    return cleaned


def _seed_ids(raw: Optional[List[int]]) -> Optional[List[int]]:
    if raw is None:
        return None
    unique: List[int] = []
    seen = set()
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > _MAX_BIGINT:
            raise HTTPException(400, "seedSubmissionIds must contain positive integers.")
        if value not in seen:
            seen.add(value)
            unique.append(value)
    if len(unique) > _MAX_SEED_IDS:
        raise HTTPException(400, f"seedSubmissionIds supports at most {_MAX_SEED_IDS} ids.")
    return unique


def _visible(column: str) -> str:
    return _VISIBLE_TEMPLATE.replace("{p}", column)


def _sub_id(column: str) -> str:
    return _SUB_ID_TEMPLATE.replace("{c}", column)


def _filters(payload: str, params: List[Any], merchant_no: str, user_id: Optional[str],
             layers: Optional[List[str]], show_expired: bool, today) -> str:
    clauses = [f"{payload}->>'merchantNo' = %s"]
    params.append(merchant_no)
    if user_id is not None:
        clauses.append(f"{payload}->>'user_id' = %s")
        params.append(user_id)
    if layers is not None:
        clauses.append(f"{payload}->>'layer' = ANY(%s::text[])")
        params.append(list(layers))
    if not show_expired:
        clauses.append(_visible(payload))
        params.append(today)
    return " AND ".join(clauses)


def _build_query(collection_name: str, merchant_no: str, user_id: Optional[str],
                 seed_ids: Optional[List[int]], after_submission_id: int, seed_page_size: int,
                 top_k: int, min_score: float, layers: Optional[List[str]], show_expired: bool):
    params: List[Any] = []
    today = datetime.now(timezone.utc).date()
    directed = seed_ids is not None
    seed_limit = len(seed_ids) if directed else seed_page_size + 1
    batch_limit = len(seed_ids) if directed else seed_page_size
    near_limit = min(40, max(top_k + 4, top_k * 2 + 4))

    seed_where = _filters("payload", params, merchant_no, user_id, layers, show_expired, today)
    if directed:
        seed_extra = "AND safe.sub_id = ANY(%s::bigint[])"
        params.append(seed_ids)
    else:
        seed_extra = "AND safe.sub_id > %s"
        params.append(after_submission_id)

    params.append(seed_limit)
    params.append(batch_limit)
    params.append(seed_page_size)
    params.append(directed)
    cand_where = _filters("m.payload", params, merchant_no, user_id, layers, show_expired, today)
    params.append(near_limit)
    params.append(top_k)
    params.append(min_score)

    template = """
        WITH seeds AS MATERIALIZED (
            SELECT DISTINCT ON (safe.sub_id) safe.sub_id, safe.id, safe.vector
            FROM (
                SELECT {seed_sub_id} AS sub_id, id, vector
                FROM {table}
                WHERE {seed_where}
                  AND vector IS NOT NULL
            ) safe
            WHERE safe.sub_id IS NOT NULL {seed_extra}
            ORDER BY safe.sub_id ASC, safe.id DESC
            LIMIT %s
        ), batch AS MATERIALIZED (
            SELECT sub_id, id, vector
            FROM seeds
            ORDER BY sub_id ASC
            LIMIT %s
        ), summary AS (
            SELECT
                (SELECT count(*)::int FROM batch) AS seed_count,
                COALESCE((SELECT max(sub_id) FROM batch), 0)::bigint AS next_after,
                ((SELECT count(*) FROM seeds) > %s AND NOT %s::boolean) AS has_more
        ), near AS (
            SELECT
                s.sub_id AS seed_sub_id,
                p.id AS cand_id,
                {cand_sub_id} AS cand_sub_id,
                p.dist
            FROM batch s
            CROSS JOIN LATERAL (
                SELECT m.id, m.payload, (m.vector <=> s.vector) AS dist
                FROM {table} m
                WHERE m.vector IS NOT NULL
                  AND m.id <> s.id
                  AND {candidate_sub_id} IS NOT NULL
                  AND {candidate_sub_id} <> s.sub_id
                  AND {cand_where}
                ORDER BY m.vector <=> s.vector
                LIMIT %s
            ) p
        ), dedup AS (
            SELECT seed_sub_id, cand_sub_id, min(dist) AS dist
            FROM near
            WHERE cand_sub_id IS NOT NULL AND cand_sub_id <> seed_sub_id
            GROUP BY seed_sub_id, cand_sub_id
        ), top_pairs AS (
            SELECT seed_sub_id, cand_sub_id, dist
            FROM (
                SELECT seed_sub_id, cand_sub_id, dist,
                       ROW_NUMBER() OVER (
                           PARTITION BY seed_sub_id ORDER BY dist ASC, cand_sub_id ASC
                       ) AS rn
                FROM dedup
            ) ranked
            WHERE rn <= %s AND (1 - dist) >= %s
        )
        SELECT t.seed_sub_id, t.cand_sub_id, (1 - t.dist) AS score,
               s.seed_count, s.next_after, s.has_more
        FROM summary s
        LEFT JOIN top_pairs t ON TRUE
        ORDER BY t.dist ASC NULLS LAST, LEAST(t.seed_sub_id, t.cand_sub_id) ASC,
                 GREATEST(t.seed_sub_id, t.cand_sub_id) ASC
    """
    query = sql.SQL(template).format(
        table=sql.Identifier(collection_name),
        seed_sub_id=sql.SQL(_sub_id("payload")),
        seed_where=sql.SQL(seed_where),
        seed_extra=sql.SQL(seed_extra),
        cand_sub_id=sql.SQL(_sub_id("p.payload")),
        candidate_sub_id=sql.SQL(_sub_id("m.payload")),
        cand_where=sql.SQL(cand_where),
    )
    return query, params


def _configure_search(cursor):
    cursor.execute("SET TRANSACTION READ ONLY")
    cursor.execute(f"SET LOCAL statement_timeout = '{_STATEMENT_TIMEOUT}'")
    # JSON filters can make the planner prefer a full candidate scan for every seed.
    cursor.execute("SET LOCAL enable_seqscan = off")
    # The unavoidable seed scan now has an inflated cost that would trigger JIT.
    cursor.execute("SET LOCAL jit = off")
    # Continue past the first ef_search hits when pgvector filters out unrelated rows.
    cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")


def find_similar_pairs(store, merchant_no: str, user_id: Optional[str] = None,
                       seed_submission_ids: Optional[List[int]] = None,
                       after_submission_id: int = 0, seed_page_size: int = 500,
                       top_k: int = 8, min_score: float = 0.85,
                       layers: Optional[List[str]] = None,
                       show_expired: bool = False) -> dict:
    merchant_no = _identifier(merchant_no, "merchantNo")
    if user_id is not None:
        user_id = _identifier(user_id, "userId")
    seed_ids = _seed_ids(seed_submission_ids)
    if isinstance(after_submission_id, bool) or not isinstance(after_submission_id, int) \
            or after_submission_id < 0 or after_submission_id > _MAX_BIGINT:
        raise HTTPException(400, "afterSubmissionId must be a non-negative integer.")
    if isinstance(seed_page_size, bool) or not isinstance(seed_page_size, int) \
            or not 1 <= seed_page_size <= 1000:
        raise HTTPException(400, "seedPageSize must be between 1 and 1000.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
        raise HTTPException(400, "topK must be between 1 and 20.")
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) \
            or not math.isfinite(min_score) or not 0.5 <= min_score <= 1.0:
        raise HTTPException(400, "minScore must be between 0.5 and 1.0.")
    if layers is not None:
        if not isinstance(layers, list) or any(not isinstance(layer, str) or "\x00" in layer for layer in layers):
            raise HTTPException(400, "layers must be a list of strings.")

    if seed_ids is not None and not seed_ids:
        return {
            "results": [],
            "seedCount": 0,
            "nextAfterSubmissionId": after_submission_id,
            "hasMore": False,
        }

    store._ensure_collection()  # Match PGVector.search before taking a connection from the pool.
    query, params = _build_query(
        store.collection_name, merchant_no, user_id, seed_ids, after_submission_id,
        seed_page_size, top_k, float(min_score), layers, show_expired,
    )
    with store.connection_pool.connection() as conn:
        with conn.transaction(), conn.cursor() as cursor:
            _configure_search(cursor)
            cursor.execute(query, params)
            rows = cursor.fetchall()

    if not rows:
        return {"results": [], "seedCount": 0, "nextAfterSubmissionId": 0, "hasMore": False}
    _, _, _, seed_count, next_after, has_more = rows[0]
    pairs = {}
    for seed_sub_id, cand_sub_id, score, *_ in rows:
        if seed_sub_id is None or cand_sub_id is None or score is None:
            continue
        value = float(score)
        if not math.isfinite(value) or seed_sub_id == cand_sub_id:
            continue
        left, right = (seed_sub_id, cand_sub_id) if seed_sub_id < cand_sub_id else (cand_sub_id, seed_sub_id)
        key = (int(left), int(right))
        if key not in pairs or value > pairs[key]:
            pairs[key] = value
    ordered = sorted(pairs.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    results = [
        {
            "leftId": left,
            "rightId": right,
            "score": score,
            "isScoreOne": score >= _SCORE_ONE_THRESHOLD,
        }
        for (left, right), score in ordered
    ]
    return {
        "results": results,
        "seedCount": int(seed_count),
        "nextAfterSubmissionId": int(next_after),
        "hasMore": bool(has_more),
    }
