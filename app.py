"""
Weather Intelligence Databricks App.

Part 1:
    POST /weather/sync

Part 3:
    POST /weather/search

Helpful inspection endpoints:
    GET /healthz
    GET /weather/documents?limit=20
    GET /weather/stats
"""

from __future__ import annotations

import json
import logging
import os

import requests
from flask import Flask, jsonify, render_template, request
from psycopg2.extras import execute_values

import lakebase
from weather_client import WeatherClient
from weather_embeddings import (
    EMBEDDING_MODEL_NAME,
    embed_query,
    vector_literal,
)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("weather-intelligence")

app = Flask(__name__)


@app.get("/")
def index():
    return render_template(
        "index.html",
        embedding_model=EMBEDDING_MODEL_NAME,
    )


@app.errorhandler(Exception)
def handle_exception(err):
    logger.exception("Unhandled exception")
    status_code = getattr(err, "code", 500)
    if not isinstance(status_code, int):
        status_code = 500
    return jsonify({"error": str(err)}), status_code


@app.get("/healthz")
def healthz():
    return jsonify(
        {
            "status": "ok",
            "service": "weather-intelligence",
            "embedding_model": EMBEDDING_MODEL_NAME,
        }
    )


def _upsert_weather_documents(documents: list[dict]) -> int:
    if not documents:
        return 0

    rows = [
        (
            document["id"],
            document["location"],
            document.get("latitude"),
            document.get("longitude"),
            document["source_type"],
            document.get("headline"),
            document["narrative_text"],
            document.get("issued_at"),
            document.get("effective_at"),
            document.get("expires_at"),
            json.dumps(document["payload"]),
        )
        for document in documents
    ]

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(
                cur,
                f"""
                INSERT INTO {lakebase.WEATHER_DOCUMENTS_TABLE} (
                    id,
                    location,
                    latitude,
                    longitude,
                    source_type,
                    headline,
                    narrative_text,
                    issued_at,
                    effective_at,
                    expires_at,
                    payload,
                    synced_at
                )
                VALUES %s
                ON CONFLICT (id) DO UPDATE SET
                    location = EXCLUDED.location,
                    latitude = EXCLUDED.latitude,
                    longitude = EXCLUDED.longitude,
                    source_type = EXCLUDED.source_type,
                    headline = EXCLUDED.headline,
                    narrative_text = EXCLUDED.narrative_text,
                    issued_at = EXCLUDED.issued_at,
                    effective_at = EXCLUDED.effective_at,
                    expires_at = EXCLUDED.expires_at,
                    payload = EXCLUDED.payload,
                    synced_at = now()
                """,
                rows,
                template=(
                    "(%s, %s, %s, %s, %s, %s, %s, "
                    "%s, %s, %s, %s::jsonb, now())"
                ),
                page_size=100,
            )
            conn.commit()

    return len(rows)


@app.post("/weather/sync")
def sync_weather():
    """
    Example:
        {
          "locations": ["Chicago, IL", "Austin, TX"],
          "limit": 50
        }

    For Free Edition environments where the public geocoder is unavailable,
    coordinates avoid the geocoding request:
        {
          "locations": [
            {"name":"Chicago, IL","lat":41.8781,"lon":-87.6298}
          ]
        }
    """
    body = request.get_json(silent=True) or {}
    locations = body.get("locations")

    if not isinstance(locations, list) or not locations:
        return jsonify({"error": "'locations' must be a non-empty list"}), 400

    if len(locations) > 20:
        return jsonify({"error": "A maximum of 20 locations may be synced at once"}), 400

    try:
        limit = int(body.get("limit", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "'limit' must be an integer"}), 400

    limit = max(1, min(limit, 100))

    lakebase.ensure_weather_documents_table()
    client = WeatherClient()

    documents: list[dict] = []
    errors: list[dict] = []

    for location in locations:
        try:
            documents.extend(client.get_weather_documents(location, limit=limit))
        except (ValueError, requests.RequestException) as exc:
            errors.append({"location": location, "error": str(exc)})

    if not documents and errors:
        return jsonify({"synced": 0, "errors": errors}), 502

    synced = _upsert_weather_documents(documents)

    return jsonify(
        {
            "synced": synced,
            "documents_fetched": len(documents),
            "locations": locations,
            "limit_per_location": limit,
            "errors": errors,
            "next_step": (
                "Run notebooks/ingest_weather_embeddings.py before /weather/search."
            ),
        }
    )


@app.post("/weather/search")
def search_weather():
    """
    Body:
        {"query": "risk of flooding near rivers", "top_k": 5}

    Optional:
        {"query": "...", "top_k": 5, "source_type": "alert"}
    """
    body = request.get_json(silent=True) or {}
    query = body.get("query")

    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "'query' must be a non-empty string"}), 400

    query = query.strip()

    try:
        top_k = int(body.get("top_k", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "'top_k' must be an integer"}), 400
    top_k = max(1, min(top_k, 20))

    source_type = body.get("source_type")
    if source_type is not None and source_type not in {"alert", "forecast"}:
        return jsonify({"error": "'source_type' must be 'alert' or 'forecast'"}), 400

    # This also creates the vector table/index if they do not exist yet.
    lakebase.ensure_weather_embeddings_table()

    exists = lakebase.run_query(
        f"SELECT 1 FROM {lakebase.WEATHER_EMBEDDINGS_TABLE} LIMIT 1"
    )
    if not exists:
        return jsonify(
            {
                "query": query,
                "top_k": top_k,
                "results": [],
                "message": (
                    "weather_embeddings is empty. Run "
                    "notebooks/ingest_weather_embeddings.py after syncing weather "
                    "documents."
                ),
            }
        )

    query_vector = vector_literal(embed_query(query))

    where_clause = ""
    params: list = [query_vector]
    if source_type:
        where_clause = "WHERE d.source_type = %s"
        params.append(source_type)

    params.extend([query_vector, top_k])

    rows = lakebase.run_query(
        f"""
        SELECT
            d.id AS document_id,
            d.location,
            d.source_type,
            d.headline,
            d.effective_at,
            e.chunk_index,
            e.chunk_text,
            1 - (e.embedding <=> %s::vector) AS similarity
        FROM {lakebase.WEATHER_EMBEDDINGS_TABLE} e
        JOIN {lakebase.WEATHER_DOCUMENTS_TABLE} d
          ON d.id = e.document_id
        {where_clause}
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
        """,
        tuple(params),
    )

    results = []
    for row in rows:
        results.append(
            {
                "document_id": row["document_id"],
                "location": row["location"],
                "source_type": row["source_type"],
                "headline": row["headline"],
                "effective_at": (
                    row["effective_at"].isoformat()
                    if row.get("effective_at") is not None
                    else None
                ),
                "chunk_index": row["chunk_index"],
                "chunk_text": row["chunk_text"],
                "similarity": float(row["similarity"]),
            }
        )

    return jsonify(
        {
            "query": query,
            "top_k": top_k,
            "model": EMBEDDING_MODEL_NAME,
            "results": results,
        }
    )


@app.get("/weather/documents")
def list_weather_documents():
    try:
        limit = int(request.args.get("limit", "20"))
    except ValueError:
        return jsonify({"error": "'limit' must be an integer"}), 400

    limit = max(1, min(limit, 100))
    lakebase.ensure_weather_documents_table()

    rows = lakebase.run_query(
        f"""
        SELECT
            id,
            location,
            source_type,
            headline,
            narrative_text,
            issued_at,
            effective_at,
            expires_at,
            synced_at
        FROM {lakebase.WEATHER_DOCUMENTS_TABLE}
        ORDER BY synced_at DESC
        LIMIT %s
        """,
        (limit,),
    )
    return jsonify(rows)


@app.get("/weather/stats")
def weather_stats():
    lakebase.ensure_weather_documents_table()
    rows = lakebase.run_query(
        f"""
        SELECT
            COUNT(*) AS documents,
            COUNT(*) FILTER (WHERE source_type = 'alert') AS alerts,
            COUNT(*) FILTER (WHERE source_type = 'forecast') AS forecasts
        FROM {lakebase.WEATHER_DOCUMENTS_TABLE}
        """
    )

    try:
        embedding_rows = lakebase.run_query(
            f"SELECT COUNT(*) AS embeddings FROM {lakebase.WEATHER_EMBEDDINGS_TABLE}"
        )
        embeddings = embedding_rows[0]["embeddings"]
    except Exception:
        embeddings = 0

    result = rows[0] if rows else {"documents": 0, "alerts": 0, "forecasts": 0}
    result["embeddings"] = embeddings
    return jsonify(result)


if __name__ == "__main__":
    # Databricks Apps injects DATABRICKS_APP_PORT at runtime.
    # Fall back to port 8000 for local development.
    host = "0.0.0.0"
    port = int(os.getenv("DATABRICKS_APP_PORT", "8000"))
    app.run(debug=False, host=host, port=port)
