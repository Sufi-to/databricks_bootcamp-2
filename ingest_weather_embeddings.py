"""
Part 2 - Weather embedding ingestion.

Run from the repository root:
    python ingest_weather_embeddings.py

Optional:
    python ingest_weather_embeddings.py --limit 200 --batch-size 32

This script:
1. Reads new/changed rows from weather_documents through psycopg2.
2. Chunks narrative_text with 800-char windows / 100-char overlap.
3. Embeds chunks with sentence-transformers/all-MiniLM-L6-v2 (384 dims).
4. Replaces embeddings for each changed document transactionally.
5. Writes vectors with psycopg2.extras.execute_values and %s::vector casts.

No Spark/JDBC write path is used.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from psycopg2.extras import execute_values

import lakebase
from weather_embeddings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    chunk_text,
    embed_texts,
    embedding_row_id,
    vector_literal,
)


@dataclass
class Document:
    id: str
    narrative_text: str


def load_documents_needing_embeddings(limit: int) -> list[Document]:
    """
    Pick documents that have never been embedded with this model, or whose raw
    source row has been re-synced after its most recent embedding.
    """
    rows = lakebase.run_query(
        f"""
        SELECT d.id, d.narrative_text
        FROM {lakebase.WEATHER_DOCUMENTS_TABLE} d
        LEFT JOIN (
            SELECT document_id, MAX(created_at) AS last_embedded_at
            FROM {lakebase.WEATHER_EMBEDDINGS_TABLE}
            WHERE model_name = %s
            GROUP BY document_id
        ) e
          ON e.document_id = d.id
        WHERE d.narrative_text IS NOT NULL
          AND btrim(d.narrative_text) <> ''
          AND (
                e.document_id IS NULL
                OR d.synced_at > e.last_embedded_at
              )
        ORDER BY d.synced_at ASC
        LIMIT %s
        """,
        (EMBEDDING_MODEL_NAME, limit),
    )
    return [Document(id=row["id"], narrative_text=row["narrative_text"]) for row in rows]


def build_embedding_rows(documents: list[Document], batch_size: int) -> list[tuple]:
    pending: list[tuple[str, int, str]] = []

    for document in documents:
        chunks = chunk_text(document.narrative_text)
        for chunk_index, text in enumerate(chunks):
            pending.append((document.id, chunk_index, text))

    if not pending:
        return []

    vectors = embed_texts([item[2] for item in pending], batch_size=batch_size)

    rows: list[tuple] = []
    for (document_id, chunk_index, text), vector in zip(pending, vectors):
        rows.append(
            (
                embedding_row_id(document_id, chunk_index),
                document_id,
                chunk_index,
                text,
                vector_literal(vector),
                EMBEDDING_MODEL_NAME,
            )
        )

    return rows


def replace_embeddings(documents: list[Document], rows: list[tuple]) -> int:
    """
    Replace all embeddings for selected documents in one transaction.

    This matters when a forecast update becomes shorter: stale old chunks are
    removed rather than left searchable.
    """
    if not documents:
        return 0

    document_ids = [document.id for document in documents]

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                DELETE FROM {lakebase.WEATHER_EMBEDDINGS_TABLE}
                WHERE model_name = %s
                  AND document_id = ANY(%s)
                """,
                (EMBEDDING_MODEL_NAME, document_ids),
            )

            if rows:
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {lakebase.WEATHER_EMBEDDINGS_TABLE} (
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
                    rows,
                    template="(%s, %s, %s, %s, %s::vector, %s, now())",
                    page_size=100,
                )

            conn.commit()

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed weather_documents into Lakebase")
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum raw documents to process in this run (default: 500)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="SentenceTransformer encode batch size (default: 32)",
    )
    args = parser.parse_args()

    limit = max(1, min(args.limit, 5000))
    batch_size = max(1, min(args.batch_size, 256))

    print("Ensuring Lakebase weather + pgvector schema...")
    lakebase.ensure_weather_embeddings_table()

    documents = load_documents_needing_embeddings(limit)
    if not documents:
        print("No new or changed weather documents need embeddings.")
        return

    print(
        f"Embedding {len(documents)} documents with {EMBEDDING_MODEL_NAME} "
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})..."
    )

    rows = build_embedding_rows(documents, batch_size=batch_size)
    written = replace_embeddings(documents, rows)

    print(
        f"Done. Processed {len(documents)} documents and wrote "
        f"{written} chunk embeddings."
    )


if __name__ == "__main__":
    main()
