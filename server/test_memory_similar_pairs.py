"""From the repository root, use a disposable database with no exposed ports.

    db=$(docker run -d --rm --network none --tmpfs /var/lib/postgresql/data \
        -e POSTGRES_HOST_AUTH_METHOD=trust pgvector/pgvector:pg17)
    trap 'docker stop "$db"' EXIT
    until docker exec "$db" pg_isready -h 127.0.0.1 -U postgres >/dev/null; do sleep 1; done
    docker exec "$db" psql -U postgres -c 'CREATE EXTENSION vector'
    docker run --rm --network "container:$db" -v "$PWD/server:/test:ro" -w /test \
        -e AUTH_DISABLED=true -e MEM0_TELEMETRY=false -e MEM0_SIMILAR_PAIRS_TEST=1 \
        --entrypoint python mem0-dev-mem0:latest -B -m unittest test_memory_similar_pairs
"""

import json
import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from psycopg import sql

SHARED_USER = "ANTENET_GLOBAL"
MISSING = object()


def vec(*components):
    return "[" + ",".join(f"{value:.12f}" for value in components) + "]"


def direction(degrees):
    radians = math.radians(degrees)
    return (math.cos(radians), math.sin(radians))


def payload(submission_id=MISSING, merchant="M", user_id=SHARED_USER, layer=None, expiration_date=None):
    data = {"merchantNo": merchant, "user_id": user_id}
    if submission_id is not MISSING:
        data["submissionId"] = submission_id
    if layer is not None:
        data["layer"] = layer
    if expiration_date is not None:
        data["expiration_date"] = expiration_date
    return data


@unittest.skipUnless(os.getenv("MEM0_SIMILAR_PAIRS_TEST") == "1", "requires isolated loopback pgvector")
class SimilarPairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi import FastAPI, Request
        from fastapi.testclient import TestClient
        from psycopg_pool import ConnectionPool

        with patch("server_state.initialize_state"):
            import main
            import memory_similar_pairs

        cls.main = main
        cls.similar_pairs = memory_similar_pairs
        pool = ConnectionPool("host=127.0.0.1 dbname=postgres user=postgres", min_size=1, max_size=1, timeout=3)
        cls.addClassCleanup(pool.close)
        cls.pool = pool
        cls.memory = Mock()
        cls.store = cls.memory.vector_store
        cls.store.connection_pool = pool
        cls.store.collection_name = "unused"
        cls.enterClassContext(patch.object(main, "get_memory_instance", return_value=cls.memory))

        def auth(request: Request):
            request.state.auth_type = request.headers.get("kind", "bearer")
            role = request.headers.get("role", "user")
            return None if role == "none" else SimpleNamespace(role=role)

        app = FastAPI()
        app.dependency_overrides[main.verify_auth] = auth
        app.post("/memories/similar-pairs")(main.similar_pairs)
        cls.client = TestClient(app, raise_server_exceptions=False)
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        self.store._ensure_collection.reset_mock()

    def drop_table(self, name):
        with self.pool.connection() as conn:
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(name)))

    def make_table(self, rows, hnsw=False):
        name = "sp_" + uuid4().hex
        self.addCleanup(self.drop_table, name)
        with self.pool.connection() as conn:
            conn.execute(sql.SQL(
                "CREATE TABLE {} (id uuid PRIMARY KEY, payload jsonb, vector vector(2))"
            ).format(sql.Identifier(name)))
            for data, vector in rows:
                conn.execute(
                    sql.SQL("INSERT INTO {} (id, payload, vector) VALUES (%s, %s::jsonb, %s::vector)")
                    .format(sql.Identifier(name)),
                    (str(uuid4()), json.dumps(data), vector),
                )
            if hnsw:
                conn.execute(
                    sql.SQL("CREATE INDEX {} ON {} USING hnsw (vector vector_cosine_ops)")
                    .format(sql.Identifier(name + "_hnsw"), sql.Identifier(name))
                )
        self.store.collection_name = name
        return name

    def post(self, body, role="admin", kind="bearer", status=200):
        response = self.client.post(
            "/memories/similar-pairs", json=body, headers={"role": role, "kind": kind}
        )
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_cursor_pagination(self):
        angles = {1: 0, 2: 10, 3: 90, 4: 150, 5: 200, 6: 205}
        self.make_table([
            (payload(sub, merchant="M_PAGE"), vec(*direction(angle)))
            for sub, angle in angles.items()
        ])
        first = self.post({
            "merchantNo": "M_PAGE", "afterSubmissionId": 0, "seedPageSize": 2,
            "topK": 1, "minScore": 0.8,
        })
        self.assertEqual(first["seedCount"], 2)
        self.assertEqual(first["nextAfterSubmissionId"], 2)
        self.assertTrue(first["hasMore"])
        self.assertEqual(len(first["results"]), 1)
        self.assertEqual((first["results"][0]["leftId"], first["results"][0]["rightId"]), (1, 2))
        self.assertAlmostEqual(first["results"][0]["score"], math.cos(math.radians(10)), places=4)
        self.assertFalse(first["results"][0]["isScoreOne"])

        middle = self.post({
            "merchantNo": "M_PAGE", "afterSubmissionId": 2, "seedPageSize": 2,
            "topK": 1, "minScore": 0.8,
        })
        self.assertEqual(middle["results"], [])
        self.assertEqual(middle["seedCount"], 2)
        self.assertEqual(middle["nextAfterSubmissionId"], 4)
        self.assertTrue(middle["hasMore"])

        last = self.post({
            "merchantNo": "M_PAGE", "afterSubmissionId": 4, "seedPageSize": 2,
            "topK": 1, "minScore": 0.8,
        })
        self.assertEqual(last["seedCount"], 2)
        self.assertEqual(last["nextAfterSubmissionId"], 6)
        self.assertFalse(last["hasMore"])
        self.assertEqual([(item["leftId"], item["rightId"]) for item in last["results"]], [(5, 6)])

        empty = self.post({
            "merchantNo": "M_PAGE", "afterSubmissionId": 6, "seedPageSize": 2,
            "topK": 1, "minScore": 0.8,
        })
        self.assertEqual((empty["results"], empty["seedCount"], empty["nextAfterSubmissionId"], empty["hasMore"]),
                         ([], 0, 0, False))

        seen_seeds = first["seedCount"] + middle["seedCount"] + last["seedCount"]
        seen_pairs = {
            (item["leftId"], item["rightId"])
            for page in (first, middle, last) for item in page["results"]
        }
        self.assertEqual(seen_seeds, 6)
        self.assertEqual(seen_pairs, {(1, 2), (5, 6)})

    def test_directed_seeds_and_empty_list(self):
        angles = {101: 0, 102: 5, 103: 90, 104: 95}
        self.make_table([
            (payload(sub, merchant="M_DIR"), vec(*direction(angle)))
            for sub, angle in angles.items()
        ])
        result = self.post({
            "merchantNo": "M_DIR", "seedSubmissionIds": [101, 103, 101],
            "topK": 2, "minScore": 0.8,
        })
        self.assertEqual(result["seedCount"], 2)
        self.assertEqual(result["nextAfterSubmissionId"], 103)
        self.assertFalse(result["hasMore"])
        self.assertEqual(
            {(item["leftId"], item["rightId"]) for item in result["results"]},
            {(101, 102), (103, 104)},
        )
        self.assertTrue(all(set(item) == {"leftId", "rightId", "score", "isScoreOne"}
                            for item in result["results"]))

        partial = self.post({
            "merchantNo": "M_DIR", "seedSubmissionIds": [101, 999],
            "topK": 2, "minScore": 0.8,
        })
        self.assertEqual(partial["seedCount"], 1)
        self.assertEqual(partial["nextAfterSubmissionId"], 101)
        self.assertFalse(partial["hasMore"])
        self.assertEqual({(item["leftId"], item["rightId"]) for item in partial["results"]}, {(101, 102)})

        missing = self.post({
            "merchantNo": "M_DIR", "seedSubmissionIds": [999],
            "topK": 2, "minScore": 0.8,
        })
        self.assertEqual((missing["results"], missing["seedCount"], missing["nextAfterSubmissionId"],
                          missing["hasMore"]), ([], 0, 0, False))

        self.store._ensure_collection.reset_mock()
        empty = self.post({
            "merchantNo": "M_DIR", "seedSubmissionIds": [], "afterSubmissionId": 7,
        })
        self.assertEqual(empty, {
            "results": [], "seedCount": 0, "nextAfterSubmissionId": 7, "hasMore": False,
        })
        self.store._ensure_collection.assert_not_called()

    def test_invalid_submission_ids_ignored(self):
        rows = [
            (payload(1, merchant="M_DIRTY"), vec(1, 0)),
            (payload(2, merchant="M_DIRTY"), vec(*direction(5))),
            (payload("", merchant="M_DIRTY"), vec(1, 0)),
            (payload("bad", merchant="M_DIRTY"), vec(1, 0)),
            (payload(MISSING, merchant="M_DIRTY"), vec(1, 0)),
            (payload(None, merchant="M_DIRTY"), vec(1, 0)),
            (payload("0", merchant="M_DIRTY"), vec(1, 0)),
            (payload("-3", merchant="M_DIRTY"), vec(1, 0)),
            (payload("99999999999999999999999", merchant="M_DIRTY"), vec(1, 0)),
            (payload(3, merchant="M_DIRTY"), None),
        ]
        self.make_table(rows)
        directed = self.post({
            "merchantNo": "M_DIRTY", "seedSubmissionIds": [1], "topK": 5, "minScore": 0.8,
        })
        self.assertEqual(directed["seedCount"], 1)
        self.assertEqual({(item["leftId"], item["rightId"]) for item in directed["results"]}, {(1, 2)})

        cursor = self.post({
            "merchantNo": "M_DIRTY", "topK": 5, "minScore": 0.8, "seedPageSize": 500,
        })
        self.assertEqual(cursor["seedCount"], 2)
        self.assertFalse(cursor["hasMore"])
        self.assertEqual({(item["leftId"], item["rightId"]) for item in cursor["results"]}, {(1, 2)})

    def test_duplicate_submission_rows(self):
        rows = [
            (payload(1, merchant="M_DUP"), vec(1, 0)),
            (payload(1, merchant="M_DUP"), vec(1, 0)),
            (payload(2, merchant="M_DUP"), vec(*direction(5))),
            (payload(2, merchant="M_DUP"), vec(*direction(5))),
            (payload(2, merchant="M_DUP"), vec(*direction(5))),
            (payload(3, merchant="M_DUP"), vec(*direction(10))),
            (payload(4, merchant="M_DUP"), vec(*direction(15))),
        ]
        self.make_table(rows)
        result = self.post({
            "merchantNo": "M_DUP", "seedSubmissionIds": [1], "topK": 2, "minScore": 0.5,
        })
        self.assertEqual(result["seedCount"], 1)
        self.assertEqual([(item["leftId"], item["rightId"]) for item in result["results"]], [(1, 2), (1, 3)])
        self.assertEqual(len({item["rightId"] for item in result["results"]}), 2)

        cursor = self.post({
            "merchantNo": "M_DUP", "topK": 2, "minScore": 0.5, "seedPageSize": 10,
        })
        self.assertEqual(cursor["seedCount"], 4)
        self.assertFalse(cursor["hasMore"])

    def test_candidate_filters_apply_before_nearest_neighbor_limit(self):
        rows = [
            (payload(1, merchant="M_FILTER", layer="L1"), vec(1, 0)),
            (payload(2, merchant="M_FILTER", layer="L1"), vec(*direction(10))),
        ]
        rows.extend(
            (payload(100 + index, merchant="M_OTHER", layer="L2"), vec(*direction(index / 10)))
            for index in range(1, 20)
        )
        self.make_table(rows)

        result = self.post({
            "merchantNo": "M_FILTER", "layers": ["L1"], "topK": 8, "minScore": 0.9,
        })

        self.assertEqual(result["seedCount"], 2)
        self.assertEqual(len(result["results"]), 1)
        pair = result["results"][0]
        self.assertEqual((pair["leftId"], pair["rightId"], pair["isScoreOne"]), (1, 2, False))
        self.assertAlmostEqual(pair["score"], math.cos(math.radians(10)), places=6)

    def test_filters_score_one_and_ordering(self):
        rows = [
            (payload(10, merchant="M_F", user_id="u1", layer="L1"), vec(1, 0)),
            (payload(11, merchant="M_F", user_id="u1", layer="L1"), vec(1, 0)),
            (payload(12, merchant="M_OTHER", user_id="u1", layer="L1"), vec(1, 0)),
            (payload(13, merchant="M_F", user_id="u2", layer="L1"), vec(1, 0)),
            (payload(14, merchant="M_F", user_id="u1", layer="L2"), vec(1, 0)),
            (payload(15, merchant="M_F", user_id="u1", layer="L1", expiration_date="2000-01-01"), vec(1, 0)),
            (payload(16, merchant="M_F", user_id="u1", layer="L1", expiration_date="2000-01-01"), vec(1, 0.4)),
            (payload(17, merchant="M_F", user_id="u1", layer="L1"), vec(1, 0.45)),
        ]
        self.make_table(rows)
        base = {
            "merchantNo": "M_F", "seedSubmissionIds": [10, 16], "topK": 20, "minScore": 0.9,
        }
        scoped = self.post(base)
        self.assertEqual(scoped["seedCount"], 1)
        self.assertEqual(scoped["nextAfterSubmissionId"], 10)
        self.assertFalse(scoped["hasMore"])
        self.assertEqual(
            [(item["leftId"], item["rightId"]) for item in scoped["results"]],
            [(10, 11), (10, 13), (10, 14), (10, 17)],
        )
        for item in scoped["results"][:3]:
            self.assertEqual(item["score"], 1.0)
            self.assertTrue(item["isScoreOne"])
        self.assertAlmostEqual(scoped["results"][3]["score"], 1 / math.sqrt(1.2025), places=4)
        self.assertFalse(scoped["results"][3]["isScoreOne"])

        high = self.post({**base, "minScore": 0.99})
        self.assertEqual(
            [(item["leftId"], item["rightId"]) for item in high["results"]],
            [(10, 11), (10, 13), (10, 14)],
        )

        by_user = self.post({**base, "userId": "u1"})
        self.assertEqual(
            [(item["leftId"], item["rightId"]) for item in by_user["results"]],
            [(10, 11), (10, 14), (10, 17)],
        )
        other_user = self.post({**base, "userId": "u2"})
        self.assertEqual((other_user["results"], other_user["seedCount"], other_user["nextAfterSubmissionId"]),
                         ([], 0, 0))

        by_layer = self.post({**base, "layers": ["L1"]})
        self.assertEqual(
            [(item["leftId"], item["rightId"]) for item in by_layer["results"]],
            [(10, 11), (10, 13), (10, 17)],
        )

        expired = self.post({**base, "userId": "u1", "layers": ["L1"], "showExpired": True})
        self.assertEqual((expired["seedCount"], expired["nextAfterSubmissionId"]), (2, 16))
        pairs = [(item["leftId"], item["rightId"]) for item in expired["results"]]
        self.assertEqual(
            pairs,
            [(10, 11), (10, 15), (16, 17), (10, 16), (11, 16), (15, 16), (10, 17)],
        )
        flags = [item["isScoreOne"] for item in expired["results"]]
        self.assertEqual(flags, [True, True, False, False, False, False, False])

    def test_auth_and_validation(self):
        base = {"merchantNo": "M_AUTH", "seedSubmissionIds": []}
        self.post(base, role="user", kind="bearer", status=403)
        self.post(base, role="none", kind="bearer", status=403)
        self.post(base, role="admin", kind="bearer", status=200)
        self.post(base, role="none", kind="admin_api_key", status=200)
        self.post(base, role="none", kind="disabled", status=200)

        for body in (
            {},
            {"merchantNo": ""}, {"merchantNo": "   "}, {"merchantNo": "A B"},
            {"merchantNo": "M_AUTH", "userId": "u 1"},
            {"merchantNo": "M_AUTH", "seedSubmissionIds": ["abc"]},
            {"merchantNo": "M_AUTH", "topK": 0},
            {"merchantNo": "M_AUTH", "topK": 21},
            {"merchantNo": "M_AUTH", "minScore": 0.49},
            {"merchantNo": "M_AUTH", "minScore": 1.01},
            {"merchantNo": "M_AUTH", "afterSubmissionId": -1},
            {"merchantNo": "M_AUTH", "seedPageSize": 0},
            {"merchantNo": "M_AUTH", "seedPageSize": 1001},
            {"merchantNo": "M_AUTH", "layers": "L1"},
            {"merchantNo": "M_AUTH", "layers": ["L1", 2]},
        ):
            with self.subTest(body=body):
                response = self.client.post(
                    "/memories/similar-pairs", json=body, headers={"role": "admin", "kind": "bearer"}
                )
                self.assertIn(response.status_code, (400, 422), response.text)

        for ids in ([0], [-1], [1.5], [True], [True, 1], list(range(1, 1003))):
            with self.subTest(ids=len(ids)):
                response = self.client.post(
                    "/memories/similar-pairs",
                    json={"merchantNo": "M_AUTH", "seedSubmissionIds": ids},
                    headers={"role": "admin", "kind": "bearer"},
                )
                self.assertIn(response.status_code, (400, 422), response.text)

        response = self.client.post(
            "/memories/similar-pairs",
            content='{"merchantNo":"M_AUTH","seedSubmissionIds":[],"minScore":NaN}',
            headers={"Content-Type": "application/json", "role": "admin", "kind": "bearer"},
        )
        self.assertIn(response.status_code, (400, 422), response.text)

    def test_filtered_hnsw_continues_past_initial_search(self):
        # Both valid rows are farther apart than any of the excluded layer's rows.
        rows = [(payload(1, layer="L1"), vec(1, 0)), (payload(2, layer="L1"), vec(*direction(10)))]
        rows.extend((payload(i, layer="L2"), vec(*direction(i / 10))) for i in range(3, 83))
        name = self.make_table(rows, hnsw=True)
        query, params = self.similar_pairs._build_query(name, "M", None, [1], 0, 500, 8, 0.9, ["L1"], False)
        settings = "SELECT current_setting('enable_seqscan'), current_setting('jit'), current_setting('hnsw.iterative_scan')"
        with self.pool.connection() as conn:
            before = conn.execute(settings).fetchone()
        with self.pool.connection() as conn, conn.cursor() as cursor:
            self.similar_pairs._configure_search(cursor)
            cursor.execute("SET LOCAL hnsw.ef_search = 40")
            cursor.execute("SET LOCAL hnsw.iterative_scan = off")
            plan = cursor.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + query, params).fetchone()[0]
            self.assertIn(name + "_hnsw", json.dumps(plan))
            # Without iteration the first 40 hits are all ineligible.
            self.assertIsNone(cursor.execute(query, params).fetchone()[1])
        for ids in ([1], None):
            result = self.post({"merchantNo": "M", "layers": ["L1"], "minScore": 0.9, "seedSubmissionIds": ids})
            self.assertEqual([(p["leftId"], p["rightId"]) for p in result["results"]], [(1, 2)])
            self.assertEqual(result["seedCount"], 1 if ids else 2)
            # The single-connection pool must restore all local settings on checkout.
            with self.pool.connection() as conn:
                self.assertEqual(conn.execute(settings).fetchone(), before)

    def test_lateral_uses_hnsw_index(self):
        rows = [
            (payload(sub, merchant="M_HNSW"), vec(*direction((sub * 37) % 360)))
            for sub in range(1, 501)
        ]
        name = self.make_table(rows, hnsw=True)
        query, params = self.similar_pairs._build_query(
            name, "M_HNSW", None, [1], 0, 500, 8, 0.85, None, False,
        )
        with self.pool.connection() as conn, conn.cursor() as cursor:
            self.similar_pairs._configure_search(cursor)
            cursor.execute(sql.SQL("EXPLAIN (FORMAT JSON) ") + query, params)
            row = cursor.fetchone()
        plan = row[0]
        if isinstance(plan, str):
            plan = json.loads(plan)
        if isinstance(plan, dict):
            plan = [plan]
        self.assertIsInstance(plan, list)
        root = plan[0]["Plan"]

        index_nodes = []

        def walk(node, parent):
            if node.get("Node Type") == "Index Scan" and node.get("Index Name") == name + "_hnsw":
                index_nodes.append((node, parent))
            for child in node.get("Plans", []):
                walk(child, node)

        walk(root, None)
        self.assertTrue(index_nodes, json.dumps(plan, ensure_ascii=False)[:4000])
        for node, parent in index_nodes:
            self.assertEqual(node.get("Relation Name"), name)
            self.assertEqual(node.get("Alias"), "m")
            self.assertEqual(parent.get("Node Type"), "Limit")
            self.assertNotEqual(parent.get("Node Type"), "Seq Scan")
        self.assertFalse(any("Seq Scan" in json.dumps(parent) for _, parent in index_nodes))


if __name__ == "__main__":
    unittest.main()
