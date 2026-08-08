# Databricks notebook source
# MAGIC %md
# MAGIC # Weather documents to Lakebase vector embeddings
# MAGIC
# MAGIC This self-contained notebook:
# MAGIC
# MAGIC 1. Reads raw forecasts and alerts from `weather_documents`.
# MAGIC 2. Selects only new or changed documents.
# MAGIC 3. Splits narrative text into overlapping chunks.
# MAGIC 4. Embeds each chunk with `all-MiniLM-L6-v2`.
# MAGIC 5. Writes 384-dimensional vectors to `weather_embeddings`.
# MAGIC
# MAGIC It uses the same `database/lakebase-url` secret as the Databricks App.

# COMMAND ----------

# DBTITLE 1,Install notebook dependencies
# MAGIC %pip install -q "databricks-sdk>=0.30.0" "psycopg2-binary>=2.9.9" "sentence-transformers==5.6.1" "numpy>=1.26,<3"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC
# MAGIC Job parameters override these widget defaults without changing the notebook.

# COMMAND ----------

# DBTITLE 1,Configure widgets
import re

dbutils.widgets.text("documents_table", "weather_documents", "Documents table")
dbutils.widgets.text("embeddings_table", "weather_embeddings", "Embeddings table")
dbutils.widgets.text(
    "embedding_model",
    "sentence-transformers/all-MiniLM-L6-v2",
    "Embedding model",
)
dbutils.widgets.text("limit", "500", "Maximum documents")
dbutils.widgets.text("batch_size", "32", "Embedding batch size")
dbutils.widgets.text("chunk_size", "800", "Chunk size (characters)")
dbutils.widgets.text("chunk_overlap", "100", "Chunk overlap (characters)")
dbutils.widgets.text("secret_scope", "database", "Lakebase secret scope")
dbutils.widgets.text("secret_key", "lakebase-url", "Lakebase secret key")

DOCUMENTS_TABLE = dbutils.widgets.get("documents_table")
EMBEDDINGS_TABLE = dbutils.widgets.get("embeddings_table")
EMBEDDING_MODEL = dbutils.widgets.get("embedding_model")
LIMIT = max(1, min(int(dbutils.widgets.get("limit")), 5000))
BATCH_SIZE = max(1, min(int(dbutils.widgets.get("batch_size")), 256))
CHUNK_SIZE = int(dbutils.widgets.get("chunk_size"))
CHUNK_OVERLAP = int(dbutils.widgets.get("chunk_overlap"))
SECRET_SCOPE = dbutils.widgets.get("secret_scope")
SECRET_KEY = dbutils.widgets.get("secret_key")
EMBEDDING_DIM = 384

identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
for identifier in (DOCUMENTS_TABLE, EMBEDDINGS_TABLE):
    if not identifier_pattern.fullmatch(identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier!r}")

if CHUNK_SIZE <= 0:
    raise ValueError("chunk_size must be greater than zero")
if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

print(f"Documents table: {DOCUMENTS_TABLE}")
print(f"Embeddings table: {EMBEDDINGS_TABLE}")
print(f"Model: {EMBEDDING_MODEL} ({EMBEDDING_DIM} dimensions)")
print(f"Chunking: {CHUNK_SIZE} characters with {CHUNK_OVERLAP} overlap")
print(f"Run limit: {LIMIT}; batch size: {BATCH_SIZE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Lakebase connection
# MAGIC
# MAGIC The secret must contain a native-password PostgreSQL URL ending in
# MAGIC `?sslmode=require`. Do not store a generated OAuth token here because it
# MAGIC expires after one hour.

# COMMAND ----------

# DBTITLE 1,Resolve and validate the Lakebase URL
import base64
from urllib.parse import parse_qs, unquote, urlsplit

from databricks.sdk import WorkspaceClient

workspace = WorkspaceClient()
secret = workspace.secrets.get_secret(scope=SECRET_SCOPE, key=SECRET_KEY)
lakebase_url = base64.b64decode(secret.value).decode("utf-8").strip()
parsed_url = urlsplit(lakebase_url)

if parsed_url.scheme not in {"postgres", "postgresql"}:
    raise ValueError("The Lakebase secret must contain a postgresql:// URL.")
if not parsed_url.hostname or not parsed_url.username or parsed_url.password is None:
    raise ValueError("The Lakebase URL must include a host, role, and password.")
if unquote(parsed_url.password).startswith("eyJ"):
    raise ValueError(
        "The Lakebase URL appears to contain a temporary OAuth token. "
        "Replace it with a native Postgres password URL."
    )
if "require" not in parse_qs(parsed_url.query).get("sslmode", []):
    raise ValueError("The Lakebase URL must include ?sslmode=require.")

print(f"Host: {parsed_url.hostname}:{parsed_url.port or 5432}")
print(f"Database: {parsed_url.path.lstrip('/')}")
print(f"Role: {parsed_url.username}")

# COMMAND ----------

# DBTITLE 1,Test the database connection
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

with psycopg2.connect(
    lakebase_url,
    cursor_factory=RealDictCursor,
    connect_timeout=30,
    application_name="weather-embedding-notebook",
) as connection:
    with connection.cursor() as cursor:
        cursor.execute("SELECT current_database() AS database, current_user AS role")
        connection_identity = dict(cursor.fetchone())

print(f"Connected: {connection_identity}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare pgvector tables

# COMMAND ----------

# DBTITLE 1,Enable pgvector
try:
    with psycopg2.connect(lakebase_url, connect_timeout=30) as connection:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    print("pgvector is available.")
except psycopg2.Error as exc:
    print(
        "Could not create the vector extension with this role. "
        "Continuing in case it is already enabled."
    )
    print(f"Database message: {exc}")

# COMMAND ----------

# DBTITLE 1,Create the weather tables and indexes
with psycopg2.connect(lakebase_url, connect_timeout=30) as connection:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {DOCUMENTS_TABLE} (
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
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {EMBEDDINGS_TABLE} (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL
                    REFERENCES {DOCUMENTS_TABLE}(id)
                    ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}) NOT NULL,
                model_name TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (document_id, chunk_index, model_name)
            )
            """
        )
        cursor.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{EMBEDDINGS_TABLE}_document_id
            ON {EMBEDDINGS_TABLE} (document_id)
            """
        )
        cursor.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{EMBEDDINGS_TABLE}_embedding_hnsw
            ON {EMBEDDINGS_TABLE}
            USING hnsw (embedding vector_cosine_ops)
            """
        )

print("Weather and embedding tables are ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load new or changed weather documents

# COMMAND ----------

# DBTITLE 1,Select documents requiring embeddings
with psycopg2.connect(
    lakebase_url,
    cursor_factory=RealDictCursor,
    connect_timeout=30,
) as connection:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT d.id, d.location, d.source_type, d.headline, d.narrative_text
            FROM {DOCUMENTS_TABLE} d
            LEFT JOIN (
                SELECT document_id, MAX(created_at) AS last_embedded_at
                FROM {EMBEDDINGS_TABLE}
                WHERE model_name = %s
                GROUP BY document_id
            ) e ON e.document_id = d.id
            WHERE d.narrative_text IS NOT NULL
              AND btrim(d.narrative_text) <> ''
              AND (
                    e.document_id IS NULL
                    OR d.synced_at > e.last_embedded_at
                  )
            ORDER BY d.synced_at ASC
            LIMIT %s
            """,
            (EMBEDDING_MODEL, LIMIT),
        )
        documents = [dict(row) for row in cursor.fetchall()]

print(f"Found {len(documents)} new or changed documents to embed.")
if documents:
    for row in documents[:10]:
        print(
            {
                "id": row["id"],
                "location": row["location"],
                "source_type": row["source_type"],
                "headline": row["headline"],
            }
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk and embed narrative text

# COMMAND ----------

# DBTITLE 1,Build overlapping text chunks
def chunk_text(text: str) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= CHUNK_SIZE:
        return [normalized]

    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(normalized), step):
        chunk = normalized[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        if start + CHUNK_SIZE >= len(normalized):
            break
    return chunks


pending_chunks = []
for document in documents:
    for chunk_index, text in enumerate(chunk_text(document["narrative_text"])):
        pending_chunks.append(
            {
                "document_id": document["id"],
                "chunk_index": chunk_index,
                "chunk_text": text,
            }
        )

print(f"Prepared {len(pending_chunks)} chunks from {len(documents)} documents.")

# COMMAND ----------

# DBTITLE 1,Generate normalized MiniLM vectors
import os

import numpy as np
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HOME", "/tmp/huggingface")

if pending_chunks:
    print(f"Loading {EMBEDDING_MODEL}...")
    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
        cache_folder=os.environ["HF_HOME"],
    )
    actual_dimension = model.get_sentence_embedding_dimension()
    if actual_dimension != EMBEDDING_DIM:
        raise ValueError(
            f"{EMBEDDING_MODEL!r} emits {actual_dimension} dimensions; "
            f"the table requires {EMBEDDING_DIM}."
        )

    vectors = model.encode(
        [chunk["chunk_text"] for chunk in pending_chunks],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
else:
    vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

print(f"Generated {len(vectors)} vectors.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write embeddings transactionally
# MAGIC
# MAGIC Existing chunks for each changed document are deleted before replacement,
# MAGIC preventing stale chunks when a forecast becomes shorter.

# COMMAND ----------

# DBTITLE 1,Replace embeddings for processed documents
import hashlib


def embedding_id(document_id: str, chunk_index: int) -> str:
    stable = f"{document_id}|{chunk_index}|{EMBEDDING_MODEL}"
    return "weather-emb:" + hashlib.sha256(stable.encode("utf-8")).hexdigest()


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(value):.9g}" for value in vector) + "]"


embedding_rows = [
    (
        embedding_id(chunk["document_id"], chunk["chunk_index"]),
        chunk["document_id"],
        chunk["chunk_index"],
        chunk["chunk_text"],
        vector_literal(vector),
        EMBEDDING_MODEL,
    )
    for chunk, vector in zip(pending_chunks, vectors)
]

if documents:
    document_ids = [document["id"] for document in documents]
    with psycopg2.connect(lakebase_url, connect_timeout=30) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                DELETE FROM {EMBEDDINGS_TABLE}
                WHERE model_name = %s
                  AND document_id = ANY(%s)
                """,
                (EMBEDDING_MODEL, document_ids),
            )

            if embedding_rows:
                execute_values(
                    cursor,
                    f"""
                    INSERT INTO {EMBEDDINGS_TABLE} (
                        id,
                        document_id,
                        chunk_index,
                        chunk_text,
                        embedding,
                        model_name,
                        created_at
                    )
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        model_name = EXCLUDED.model_name,
                        created_at = now()
                    """,
                    embedding_rows,
                    template="(%s, %s, %s, %s, %s::vector, %s, now())",
                    page_size=100,
                )

print(f"Wrote {len(embedding_rows)} embedding rows.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify the result

# COMMAND ----------

# DBTITLE 1,Show embedding counts and recent chunks
with psycopg2.connect(
    lakebase_url,
    cursor_factory=RealDictCursor,
    connect_timeout=30,
) as connection:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM {DOCUMENTS_TABLE}) AS documents,
                (SELECT COUNT(*) FROM {EMBEDDINGS_TABLE}) AS embeddings
            """
        )
        totals = dict(cursor.fetchone())

        cursor.execute(
            f"""
            SELECT
                d.location,
                d.source_type,
                d.headline,
                e.chunk_index,
                LEFT(e.chunk_text, 160) AS chunk_preview,
                e.model_name,
                e.created_at
            FROM {EMBEDDINGS_TABLE} e
            JOIN {DOCUMENTS_TABLE} d ON d.id = e.document_id
            ORDER BY e.created_at DESC
            LIMIT 20
            """
        )
        recent_chunks = [dict(row) for row in cursor.fetchall()]

result = {
    "status": "complete",
    "documents_processed": len(documents),
    "embeddings_written": len(embedding_rows),
    "documents_total": totals["documents"],
    "embeddings_total": totals["embeddings"],
    "model": EMBEDDING_MODEL,
}

print(result)
for row in recent_chunks:
    print(row)
result
