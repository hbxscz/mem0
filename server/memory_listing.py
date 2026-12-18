"""GET /memories paging for the server's psycopg 3 pgvector store."""

import json
import math
from datetime import datetime, timezone

from fastapi import HTTPException
from psycopg import sql

_PROMOTED = {"user_id", "agent_id", "run_id", "actor_id", "role", "attributed_to", "expiration_date"}
_CORE = _PROMOTED | {"data", "hash", "created_at", "updated_at", "id", "text_lemmatized"}
_RESERVED = _CORE | {"memory", "score", "metadata", "vector", "embedding"}
_COMPARE = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _text(value):
    if isinstance(value, str) and "\x00" not in value:
        value.encode("utf-8")
        return value
    if type(value) in (int, bool) or (isinstance(value, float) and math.isfinite(value)):
        return json.dumps(value)
    raise ValueError


def _predicate(key, op, value, params):
    params.append(key)
    if op in ("eq", "ne"):
        params.append(_text(value))
        return "payload->>%s::text = %s" if op == "eq" else "payload->>%s::text <> %s"
    if op in ("in", "nin") and isinstance(value, list) and value:
        params.append([_text(v) for v in value])
        expr = "payload->>%s::text = ANY(%s::text[])"
        return expr if op == "in" else f"NOT ({expr})"
    if op in ("contains", "icontains") and isinstance(value, str):
        params.append(_text(value))
        if op == "contains":
            return "strpos(payload->>%s::text, %s) > 0"
        return "strpos(lower(payload->>%s::text), lower(%s)) > 0"
    if op in _COMPARE and type(value) in (int, float):
        # A metadata key may contain both numeric strings and arbitrary text.
        params.extend([key, key, _text(value)])
        return (
            "CASE WHEN payload->>%s::text ~ '[0-9]' AND pg_input_is_valid(payload->>%s::text, 'numeric') "
            f"THEN (payload->>%s::text)::numeric END {_COMPARE[op]} %s::numeric"
        )
    raise ValueError


def _conditions(obj, params, depth=0):
    if not isinstance(obj, dict) or (depth and not obj) or depth > 10:
        raise ValueError
    clauses = []
    for key, value in obj.items():
        if key in ("$or", "$not", "$and", "OR", "NOT", "AND"):
            if not isinstance(value, list) or not value:
                raise ValueError
            group = key.lstrip("$").upper()
            joiner = " AND " if group == "AND" else " OR "
            children = joiner.join(_conditions(child, params, depth + 1) for child in value)
            clauses.append(("NOT " if group == "NOT" else "") + f"({children})")
        elif not _text(key).strip() or key.startswith("$") or key in _RESERVED:
            raise ValueError
        elif value == "*":
            clauses.append("payload ? %s")
            params.append(key)
        elif isinstance(value, dict):
            if not value:
                raise ValueError
            clauses.extend(_predicate(key, op, operand, params) for op, operand in value.items())
        else:
            clauses.append(_predicate(key, "in" if isinstance(value, list) else "eq", value, params))
    return "(" + " AND ".join(clauses) + ")" if clauses else "TRUE"


# Only valid ISO dates before today expire. Invalid dates stay visible, as in Memory.get_all.
_VISIBLE = """CASE WHEN payload->>'expiration_date' ~ '^([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{8})$'
                  AND pg_input_is_valid(payload->>'expiration_date', 'date')
             THEN (payload->>'expiration_date')::date >= %s ELSE TRUE END"""


def _where(scope, raw, show_expired):
    params = []
    clauses = []
    try:
        for key, value in scope.items():
            value = _text(value).strip()
            if not value or any(c.isspace() for c in value):
                raise ValueError
            clauses.append(_predicate(key, "eq", value, params))
        if raw is not None:
            clauses.append(_conditions(json.loads(raw, object_pairs_hook=_unique_object), params))
            if len(params) > 1000:
                raise ValueError
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid entity identifier or metadata filters.") from exc
    if scope and not show_expired:
        clauses.append(_VISIBLE)
        params.append(datetime.now(timezone.utc).date())
    return " AND ".join(clauses) or "TRUE", params


_RESERVED_PAYLOAD_KEYS = {
    "data",
    "user_id",
    "agent_id",
    "run_id",
    "hash",
    "created_at",
    "updated_at",
    "expiration_date",
}


def serialize_admin(memory_id, payload):
    return {
        "id": memory_id,
        "memory": payload.get("data"),
        "user_id": payload.get("user_id"),
        "agent_id": payload.get("agent_id"),
        "run_id": payload.get("run_id"),
        "hash": payload.get("hash"),
        "expiration_date": payload.get("expiration_date"),
        "metadata": {k: v for k, v in payload.items() if k not in _RESERVED_PAYLOAD_KEYS},
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
    }


def _scoped(memory_id, payload):
    item = {
        "id": memory_id,
        "memory": payload.get("data", ""),
        "hash": payload.get("hash"),
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
    }
    item.update({key: payload[key] for key in _PROMOTED if key in payload})
    item["metadata"] = {k: v for k, v in payload.items() if k not in _CORE} or None
    return item


def list_page(store, scope, raw, page, page_size, include_vector, show_expired):
    where, params = _where(scope, raw, show_expired)
    offset = (page - 1) * page_size
    if offset > 2**63 - 1:
        raise HTTPException(400, "Page offset is too large.")
    store._ensure_collection()  # Match PGVector.list before taking a connection from the pool.
    table = sql.Identifier(store.collection_name)
    # One snapshot, including the count-only row for an empty page. The correlated
    # lookup is outside the materialized page so skipped rows never fetch vectors.
    vector = (
        sql.SQL(", (SELECT v.vector::text FROM {} v WHERE v.id = p.id)").format(table)
        if include_vector
        else sql.SQL("")
    )
    query = sql.SQL("""
        WITH matches AS NOT MATERIALIZED (
            SELECT id, payload, payload->>'created_at' AS created FROM {table} WHERE {where}
        ), page AS MATERIALIZED (
            SELECT * FROM matches ORDER BY created DESC NULLS LAST, id LIMIT %s OFFSET %s
        )
        SELECT counts.total, p.id, p.payload {vector}
        FROM (SELECT count(*) AS total FROM matches) counts LEFT JOIN page p ON TRUE
        ORDER BY p.created DESC NULLS LAST, p.id
    """).format(table=table, where=sql.SQL(where), vector=vector)
    with store.connection_pool.connection() as conn, conn.cursor() as cursor:
        cursor.execute(query, [*params, page_size, offset])
        rows = cursor.fetchall()
    total = rows[0][0]
    results = []
    for _, memory_id, payload, *embedding in rows:
        if memory_id is None:
            continue
        if scope:
            item = _scoped(str(memory_id), payload)
        else:
            item = serialize_admin(str(memory_id), payload or {})
        if include_vector:
            item["vector"] = json.loads(embedding[0]) if embedding[0] is not None else None
        results.append(item)
    return {
        "results": results,
        "page": page,
        "page_size": page_size,
        "total": total,
        "has_next": offset + page_size < total,
        "show_expired": show_expired if scope else True,
    }
