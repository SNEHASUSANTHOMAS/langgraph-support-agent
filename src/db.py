from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from src.config import settings


def get_conn(register_vec: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, row_factory=dict_row)
    if register_vec:
        register_vector(conn)
    return conn


def init_db() -> None:
    """Create pgvector extension, chunks, orders, and tickets tables."""
    with get_conn(register_vec=False) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id BIGSERIAL PRIMARY KEY,
                    url TEXT NOT NULL,
                    section TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({settings.embedding_dim}),
                    tsv tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', content)
                    ) STORED
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
                "ON chunks USING hnsw (embedding vector_cosine_ops);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_email TEXT NOT NULL,
                    plan TEXT NOT NULL,
                    status TEXT NOT NULL,
                    amount_cents INT NOT NULL,
                    renewal_date TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id BIGSERIAL PRIMARY KEY,
                    question TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    context TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                """
            )
        conn.commit()


def seed_orders() -> None:
    """Seed fake orders for local testing. Never use real customer data."""
    fake_orders = [
        ("1042", "alex@example.com", "Pro Monthly", "duplicate_charge", 2000, "2026-01-15"),
        ("1043", "sam@example.com", "Team Annual", "active", 24000, "2026-11-01"),
        ("1044", "jordan@example.com", "Free", "active", 0, "N/A"),
        ("1045", "casey@example.com", "Pro Annual", "cancelled", 19200, "2026-03-20"),
    ]
    with get_conn() as conn:
        with conn.cursor() as cur:
            for row in fake_orders:
                cur.execute(
                    """
                    INSERT INTO orders (
                        order_id, customer_email, plan, status, amount_cents, renewal_date
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (order_id) DO NOTHING;
                    """,
                    row,
                )
        conn.commit()


def vector_search(query_embedding: list[float], top_k: int = 5) -> list[dict[str, Any]]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, url, section, content,
                       1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_embedding, query_embedding, top_k),
            )
            return list(cur.fetchall())


def hybrid_search(
    query_text: str, query_embedding: list[float], top_k: int = 5, rrf_k: int = 60
) -> list[dict[str, Any]]:
    """Combine vector cosine similarity and Postgres full-text search via RRF."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH vec AS (
                    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rank,
                           1 - (embedding <=> %s::vector) AS vec_score
                    FROM chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT 20
                ),
                fts AS (
                    SELECT id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
                    ) AS rank
                    FROM chunks
                    WHERE tsv @@ plainto_tsquery('english', %s)
                    LIMIT 20
                )
                SELECT c.id, c.url, c.section, c.content,
                       COALESCE(vec.vec_score, 0.0) AS vec_score,
                       (
                           COALESCE(1.0 / (%s + vec.rank), 0.0) +
                           COALESCE(1.0 / (%s + fts.rank), 0.0)
                       ) AS score
                FROM chunks c
                LEFT JOIN vec ON c.id = vec.id
                LEFT JOIN fts ON c.id = fts.id
                WHERE vec.id IS NOT NULL OR fts.id IS NOT NULL
                ORDER BY score DESC
                LIMIT %s;
                """,
                (
                    query_embedding,
                    query_embedding,
                    query_embedding,
                    query_text,
                    query_text,
                    rrf_k,
                    rrf_k,
                    top_k,
                ),
            )
            return list(cur.fetchall())

