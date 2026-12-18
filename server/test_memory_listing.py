"""From the repository root, use a disposable database with no exposed ports.

    db=$(docker run -d --rm --network none --tmpfs /var/lib/postgresql/data \
        -e POSTGRES_HOST_AUTH_METHOD=trust pgvector/pgvector:pg17)
    trap 'docker stop "$db"' EXIT
    until docker exec "$db" pg_isready -h 127.0.0.1 -U postgres >/dev/null; do sleep 1; done
    docker exec "$db" psql -U postgres -c 'CREATE EXTENSION vector'
    docker run --rm --network "container:$db" -v "$PWD/server:/test:ro" -w /test \
        -e AUTH_DISABLED=true -e MEM0_TELEMETRY=false -e MEM0_LIST_TEST=1 \
        --entrypoint python mem0-dev-mem0:latest -B -m unittest test_memory_listing
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(os.getenv("MEM0_LIST_TEST") == "1", "requires isolated loopback pgvector")
class ListingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi import FastAPI, Request
        from fastapi.testclient import TestClient
        from psycopg_pool import ConnectionPool

        with patch("server_state.initialize_state"):
            import main

        pool = ConnectionPool("host=127.0.0.1 dbname=postgres user=postgres", min_size=1, max_size=1, timeout=3)
        cls.addClassCleanup(pool.close)
        with pool.connection() as conn:
            conn.execute("CREATE TEMP TABLE listing (id uuid PRIMARY KEY, payload jsonb, vector vector(2))")
            conn.execute("""
                INSERT INTO listing
                SELECT i::text::uuid, jsonb_build_object(
                    'data', 'sample', 'created_at', '2026-01-01', 'user_id', CASE WHEN n=1006 THEN 'v' ELSE 'u' END,
                    'agent_id', 'a', 'run_id', 'r', 'actor_id', 'speaker', 'role', 'user', 'attributed_to', 'u',
                    'text_lemmatized', 'hidden', 'tag', 'A_%', 'flag', true,
                    'mixed', CASE n WHEN 2 THEN '42'::jsonb WHEN 4 THEN to_jsonb('NaN'::text)
                                  ELSE to_jsonb('unset'::text) END,
                    'quantity', CASE WHEN n=1 THEN 'bad' ELSE n::text END,
                    'expiration_date', CASE n WHEN 1 THEN '2000-01-01' WHEN 2 THEN '2025-02-30'
                        WHEN 3 THEN (now() AT TIME ZONE 'UTC')::date::text END
                ), ARRAY[n,1]::vector FROM generate_series(1,1006) n, LATERAL (SELECT lpad(n::text,32,'0') i) t
            """)
            # Evaluating this expression for any row outside page 2 raises division by zero.
            conn.execute("""
                CREATE TEMP VIEW guarded AS SELECT id, payload,
                    CASE WHEN payload->>'quantity' = '3' THEN vector ELSE ARRAY[1/(length(id::text)-36),0]::vector END
                    AS vector FROM listing
            """)
        cls.memory = Mock()
        cls.store = cls.memory.vector_store
        cls.store.connection_pool = pool
        cls.store.collection_name = "listing"
        cls.store.list.return_value = [[]]
        cls.memory.get_all.return_value = {"results": []}
        cls.enterClassContext(patch.object(main, "get_memory_instance", return_value=cls.memory))

        def auth(request: Request):
            request.state.auth_type = request.headers.get("kind", "bearer")
            role = request.headers.get("role", "user")
            return None if role == "none" else SimpleNamespace(role=role)

        app = FastAPI()
        app.dependency_overrides[main.verify_auth] = auth
        app.get("/memories")(main.get_all_memories)
        cls.client = TestClient(app, raise_server_exceptions=False)
        cls.addClassCleanup(cls.client.close)

    def get(self, role="user", kind="bearer", status=200, **params):
        response = self.client.get("/memories", params=params, headers={"role": role, "kind": kind})
        self.assertEqual(response.status_code, status)
        return response.json()

    def test_first_page_initializes_missing_collection(self):
        from uuid import uuid4

        from mem0.vector_stores.pgvector import PGVector
        from psycopg_pool import ConnectionPool

        name = "empty_" + uuid4().hex
        with ConnectionPool("host=127.0.0.1 dbname=postgres user=postgres", min_size=1, max_size=1, timeout=3) as pool:
            store = PGVector(
                dbname="postgres", collection_name=name, embedding_model_dims=2, user="postgres", password=None,
                host="127.0.0.1", port=5432, diskann=False, hnsw=False, connection_pool=pool,
            )
            with patch.object(self.memory, "vector_store", store):
                self.get("admin", filters='{"user_id":"u"}', status=400)
                self.get("admin", page=2**63, status=400)
                self.assertNotIn(name, store.list_cols())
                page = self.get("admin", page=1)
                self.assertEqual((page["results"], page["total"], page["has_next"]), ([], 0, False))
                self.assertIn(name, store.list_cols())

    def test_large_page_and_empty(self):
        for page, length, more in [(2, 500, True), (3, 4, False), (4, 0, False)]:
            result = self.get(user_id="u", page=page, page_size=500, include_vector=True)
            self.assertEqual((result["total"], len(result["results"]), result["has_next"]), (1004, length, more))
            if length:
                self.assertEqual(result["results"][0]["vector"], [(page - 1) * 500 + 2, 1])

    def test_visibility(self):
        for role, kind in [("admin", "bearer"), ("none", "admin_api_key"), ("none", "disabled")]:
            raw = self.get(role, kind, page_size=1)
            self.assertEqual(raw["total"], 1006)
            self.assertTrue(raw["has_next"])
            self.assertEqual(raw["results"][0]["expiration_date"], "2000-01-01")
        scoped = self.get(user_id=" u ", agent_id="a", run_id="r", page=1)
        row = scoped["results"][0]
        self.assertEqual(row["expiration_date"], "2025-02-30")
        self.assertEqual((row["actor_id"], row["role"], row["attributed_to"]), ("speaker", "user", "u"))
        self.assertEqual(row["metadata"], {"mixed": 42, "quantity": "2", "flag": True, "tag": "A_%"})
        self.assertNotIn("vector", row)
        self.assertEqual(self.get(user_id="u", page=1, show_expired=True)["total"], 1005)

    def test_boundary(self):
        for role in ("none", "user"):
            self.get(role, page=1, status=403)
        for key in ("user_id", "agent_id", "run_id", "actor_id", "role", "id", "expiration_date", "data", "hash"):
            self.get(user_id="u", filters=json.dumps({"$or": [{key: "v"}]}), status=400)
        self.get(user_id="u", filters='{"user_id":"v"}', status=400)
        self.get(user_id="*", page=1, status=400)

    def test_invalid_filters(self):
        for raw in (
            "{",
            "[]",
            '{"k":null}',
            '{"k":NaN}',
            '{"k":{}}',
            '{"k":{"gt":true}}',
            '{"k":{"in":[{}]}}',
            '{"k":{"bad":1}}',
            '{"$or":[]}',
            '{"$not":[{}]}',
            '{"k":{"contains":3}}',
            '{"$bad":1}',
            '{"k":1,"k":2}',
        ):
            with self.subTest(raw=raw):
                self.get(user_id="u", filters=raw, status=400)

    def test_metadata(self):
        filters = {
            "$or": [{"quantity": {"gte": 1000}}, {"quantity": ["4"]}],
            "flag": True,
            "$not": [{"quantity": "5"}],
            "tag": {"icontains": "a_%"},
        }
        result = self.get(user_id="u", filters=json.dumps(filters), show_expired=True, page_size=2)
        self.assertEqual(result["total"], 7)
        self.assertTrue(result["has_next"])
        for key in ("tag' OR true --", "missing"):
            self.assertEqual(self.get(user_id="u", filters=json.dumps({key: "*"}))["total"], 0)

    def test_combined_scope_and_filters(self):
        for params in ({"agent_id": "other"}, {"run_id": "other"}):
            result = self.get(user_id="u", filters='{"flag":true}', **params)
            self.assertEqual((result["total"], result["results"], result["has_next"]), (0, [], False))
        page = self.get("admin", filters='{"quantity":{"in":[2,3]}}', page_size=1, include_vector=True)
        self.assertEqual((page["total"], page["has_next"], page["results"][0]["vector"]), (2, True, [2, 1]))

    def test_mixed_numeric(self):
        result = self.get(user_id="u", filters='{"mixed":{"gt":1}}')
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["results"][0]["metadata"]["mixed"], 42)

    def test_vector_projection(self):
        with patch.object(self.store, "collection_name", "guarded"):
            self.assertEqual(self.get(user_id="u", page=1)["total"], 1004)
            page = self.get(user_id="u", page=2, page_size=1, include_vector=True)
            self.assertEqual(page["results"][0]["vector"], [3, 1])

    def test_legacy_and_top_k(self):
        self.assertEqual(self.get("admin", top_k=0), {"results": []})
        self.store.list.assert_called_with(top_k=0)
        self.get(user_id="u", top_k=3)
        self.memory.get_all.assert_called_with(filters={"user_id": "u"}, top_k=3, show_expired=False)
        self.get("admin", page=1, top_k=3, status=400)
        self.get(user_id="u", include_vector=True, top_k=0, status=400)
