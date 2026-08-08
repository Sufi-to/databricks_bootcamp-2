"""
Lakebase (Databricks-managed Postgres) helpers for the Weather Intelligence app.

Connection order:
1. LAKEBASE_URL environment variable (useful locally or with an app secret resource).
2. Databricks secret scope/key, matching the reference repository pattern.

The homework requires psycopg2 for reads/writes to Lakebase.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from contextlib import contextmanager
from urllib.parse import parse_qs, unquote, urlsplit

import psycopg2
from databricks.sdk import WorkspaceClient
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)

_WEATHER_DOCUMENTS_TABLE = os.environ.get("WEATHER_DOCUMENTS_TABLE", "weather_documents")
_WEATHER_EMBEDDINGS_TABLE = os.environ.get("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _identifier(name: str) -> str:
    """Validate table/index identifiers that originate from environment variables."""
    if not _IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


WEATHER_DOCUMENTS_TABLE = _identifier(_WEATHER_DOCUMENTS_TABLE)
WEATHER_EMBEDDINGS_TABLE = _identifier(_WEATHER_EMBEDDINGS_TABLE)


def _validated_lakebase_url(value: str) -> str:
    """Validate the static native-password connection URL used by this project."""
    url = value.strip()
    parsed = urlsplit(url)

    if parsed.scheme not in {"postgres", "postgresql"}:
        raise RuntimeError("LAKEBASE_URL must use the postgresql:// URL scheme.")
    if not parsed.hostname or not parsed.username or parsed.password is None:
        raise RuntimeError(
            "LAKEBASE_URL must include a host, native Postgres role, and password."
        )
    if not parsed.path.lstrip("/"):
        raise RuntimeError("LAKEBASE_URL must include the Lakebase database name.")

    password = unquote(parsed.password)
    if password.startswith("eyJ"):
        raise RuntimeError(
            "LAKEBASE_URL appears to contain a temporary OAuth token. Create a native "
            "Postgres password role in Lakebase and replace database/lakebase-url."
        )

    sslmode = parse_qs(parsed.query).get("sslmode", [])
    if "require" not in sslmode:
        raise RuntimeError("LAKEBASE_URL must include ?sslmode=require.")

    return url


def _lakebase_url() -> str:
    """
    Resolve the Lakebase connection URL.

    For local development:
        export LAKEBASE_URL='postgresql://...'

    In the reference Databricks project:
        scope = database
        key   = lakebase-url
    """
    direct_url = os.environ.get("LAKEBASE_URL")
    if direct_url:
        return _validated_lakebase_url(direct_url)

    scope = os.environ.get("LAKEBASE_SECRET_SCOPE", "database")
    key = os.environ.get("LAKEBASE_SECRET_KEY", "lakebase-url")

    w = WorkspaceClient()
    secret = w.secrets.get_secret(scope=scope, key=key)
    url = base64.b64decode(secret.value).decode("utf-8")
    return _validated_lakebase_url(url)


@contextmanager
def get_connection():
    """Yield a psycopg2 connection configured with RealDictCursor."""
    conn = psycopg2.connect(
        _lakebase_url(),
        cursor_factory=RealDictCursor,
        connect_timeout=15,
        application_name="weather-intelligence-homework",
    )
    try:
        yield conn
    finally:
        conn.close()


def run_query(sql: str, params: tuple | dict | None = None) -> list[dict]:
    """Run a SELECT and return rows as dictionaries."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]


def run_write(sql: str, params: tuple | dict | None = None) -> int:
    """Run a write/DDL statement and return rowcount."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            conn.commit()
            return cur.rowcount


def ensure_weather_documents_table() -> None:
    """Create the normalized unstructured weather document store."""
    run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {WEATHER_DOCUMENTS_TABLE} (
            id TEXT PRIMARY KEY,
            location TEXT NOT NULL,
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            source_type TEXT NOT NULL
                CHECK (source_type IN ('alert', 'forecast')),
            headline TEXT,
            narrative_text TEXT NOT NULL,
            issued_at TIMESTAMPTZ,
            effective_at TIMESTAMPTZ,
            expires_at TIMESTAMPTZ,
            payload JSONB NOT NULL,
            synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{WEATHER_DOCUMENTS_TABLE}_location
        ON {WEATHER_DOCUMENTS_TABLE} (location)
        """
    )
    run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{WEATHER_DOCUMENTS_TABLE}_source_type
        ON {WEATHER_DOCUMENTS_TABLE} (source_type)
        """
    )
    run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{WEATHER_DOCUMENTS_TABLE}_effective_at
        ON {WEATHER_DOCUMENTS_TABLE} (effective_at)
        """
    )


def ensure_vector_extension() -> None:
    """
    Ensure pgvector is installed.

    The homework says pgvector is already enabled in the Lakebase instance.
    If the role cannot install extensions and it is not already installed,
    the following CREATE TABLE will fail with a useful database error.
    """
    try:
        run_write("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg2.Error as exc:
        logger.warning(
            "Could not CREATE EXTENSION vector with this role. "
            "Continuing because the homework states pgvector is already enabled. "
            "Database message: %s",
            exc,
        )


def ensure_weather_embeddings_table() -> None:
    """Create the 384-dimensional weather chunk embedding table and HNSW index."""
    ensure_weather_documents_table()
    ensure_vector_extension()

    run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {WEATHER_EMBEDDINGS_TABLE} (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL
                REFERENCES {WEATHER_DOCUMENTS_TABLE}(id)
                ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding vector(384) NOT NULL,
            model_name TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (document_id, chunk_index, model_name)
        )
        """
    )

    run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{WEATHER_EMBEDDINGS_TABLE}_document_id
        ON {WEATHER_EMBEDDINGS_TABLE} (document_id)
        """
    )

    # pgvector cosine ANN index required by the assignment.
    run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{WEATHER_EMBEDDINGS_TABLE}_embedding_hnsw
        ON {WEATHER_EMBEDDINGS_TABLE}
        USING hnsw (embedding vector_cosine_ops)
        """
    )
