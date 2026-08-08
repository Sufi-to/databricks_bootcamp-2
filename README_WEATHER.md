# Weather Intelligence — NWS → Lakebase pgvector → Flask REST API

This package completes Parts 1, 2, and 3 of the Weather Intelligence homework.

## Architecture

```text
POST /weather/sync
        |
        v
NWS /points -> NWS alerts + forecast detailedForecast
        |
        v
weather_documents (Lakebase/Postgres)
        |
        |  Databricks notebook job
        v
800-char chunks, 100-char overlap
        |
        v
sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
        |
        v
weather_embeddings.embedding vector(384)
        |
        v
HNSW index using vector_cosine_ops
        |
        v
POST /weather/search
        |
        v
ORDER BY embedding <=> query_vector
```

## Files

- `weather_client.py` — NWS client and normalization.
- `lakebase.py` — psycopg2 connection helper and weather DDL.
- `weather_embeddings.py` — shared chunking/model/vector helpers.
- `ingest_weather_embeddings.py` — reusable Part 2 ingestion logic and local CLI.
- `notebooks/ingest_weather_embeddings.py` — Databricks notebook and job entry point.
- `setup_secrets.py` — validates and stores the native-password Lakebase URL.
- `databricks.yml` and `resources/` — optional scheduled Workflow bundle.
- `app.py` — `/weather/sync` and `/weather/search`.
- `app.yaml` — Databricks Apps runtime settings.
- `requirements.txt` — shared Databricks App and serverless job dependencies.
- `sql/01_weather_schema.sql` — optional manual DDL.

## Schema decisions

### weather_documents

Raw normalized documents:

- `id TEXT PRIMARY KEY`
- `location`
- `latitude`, `longitude`
- `source_type` = `alert` or `forecast`
- `headline`
- `narrative_text` — text that will be chunked/embedded
- `issued_at`, `effective_at`, `expires_at`
- `payload JSONB` — original API payload for provenance
- `synced_at`

Forecast IDs are deterministic from location/grid/period/start-time. The narrative
itself is not part of the ID, so a revised NWS forecast updates the existing raw row.

### weather_embeddings

- `id TEXT PRIMARY KEY`
- `document_id` FK -> `weather_documents.id`
- `chunk_index`
- `chunk_text`
- `embedding vector(384)`
- `model_name`
- `created_at`

Index:

```sql
CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);
```

## Chunking + embedding

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: `384`
- Chunk size: `800` characters
- Overlap: `100` characters
- Encoding is normalized before storage.
- Writes use `psycopg2.extras.execute_values`.
- Vector text is bound as a parameter and cast with `%s::vector`.
- No Spark JDBC writes are used.

The ingestion script also detects changed raw documents. If a forecast was re-synced
after its last embedding, all chunks for that document are transactionally replaced,
which prevents stale chunks from remaining searchable.

# Databricks Free Edition deployment

Free Edition is serverless-only and quota-limited. Keep this project small:
one App and one serverless notebook task is enough.

## 1. Put the files in your Git repository

You can use this package as a standalone homework app, or copy the files into your
existing `databricks-lakebase-app-day-2-lab` repository.

If copying into the existing repo, these names intentionally coexist with the
existing Massive/news files. If you already added Part 1 manually, use these
versions so Parts 1–3 share exactly the same schema.

## 2. Lakebase secret

This package follows the reference repo convention:

- Secret scope: `database`
- Secret key: `lakebase-url`
- Secret value: your full native-password Lakebase PostgreSQL connection URL

Example shape:

```text
postgresql://ROLE:PASSWORD@HOST:5432/databricks_postgres?sslmode=require
```

Do not store a generated OAuth token in this secret; those credentials expire.
Run `setup_secrets.py` to validate and store the URL. `lakebase.py` also supports
a direct `LAKEBASE_URL` environment variable for local use.

## 3. Deploy the Databricks App

In Databricks:

1. Create/open a Git folder containing these files.
2. Go to **Apps** and create a Custom app.
3. Select the folder as the app source.
4. Add secret `database/lakebase-url` as an App resource with **Can read** and
   resource key `lakebase_url`.
5. Deploy.
6. Test `/healthz`, then `/weather/stats` to verify Lakebase.

The app uses `requirements.txt` during deployment and `app.yaml` starts the Flask application with `python app.py`. `app.py` binds to `0.0.0.0` and uses Databricks' runtime-provided `DATABRICKS_APP_PORT`.

## 4. Sync raw weather data

Preferred request if city geocoding works:

```bash
curl -X POST "$APP_URL/weather/sync" \
  -H "Content-Type: application/json" \
  -d '{
    "locations": ["Chicago, IL", "Austin, TX"],
    "limit": 50
  }'
```

More reliable in restricted environments because it skips the geocoder:

```bash
curl -X POST "$APP_URL/weather/sync" \
  -H "Content-Type: application/json" \
  -d '{
    "locations": [
      {"name": "Chicago, IL", "lat": 41.8781, "lon": -87.6298},
      {"name": "Austin, TX", "lat": 30.2672, "lon": -97.7431}
    ],
    "limit": 50
  }'
```

Inspect:

```text
GET /weather/documents?limit=20
GET /weather/stats
```

## 5. Run Part 2 on Databricks Free Edition

Use a **Lakeflow Job → Notebook task**:

- Notebook: `notebooks/ingest_weather_embeddings.py`
- Compute: Serverless
- Parameters: `limit=500`, `batch_size=32`

The notebook installs its packages with `%pip`, restarts Python, and contains the
complete ingestion flow in visible cells. The job's **Run as** identity must have
permission to read the `database` secret scope.

Run the task once after `/weather/sync`.

Equivalent local command:

```bash
python ingest_weather_embeddings.py
```

Optional:

```bash
python ingest_weather_embeddings.py --limit 500 --batch-size 32
```

Successful output ends with something similar to:

```text
Done. Processed 28 documents and wrote 28 chunk embeddings.
```

Most NWS forecast narratives fit in one chunk; long alerts can produce multiple chunks.

## 6. Search

```bash
curl -X POST "$APP_URL/weather/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "flash flood risk this weekend",
    "top_k": 5
  }'
```

Example response shape:

```json
{
  "query": "flash flood risk this weekend",
  "top_k": 5,
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "results": [
    {
      "document_id": "...",
      "location": "Chicago, IL",
      "source_type": "alert",
      "headline": "Flash Flood Warning",
      "chunk_index": 0,
      "chunk_text": "...",
      "similarity": 0.71
    }
  ]
}
```

`top_k` is clamped to 1–20. An empty query returns HTTP 400. An empty embedding
table returns a successful JSON response explaining that the ingestion script must
be run first.

Optional filter:

```json
{
  "query": "strong thunderstorms and flooding",
  "top_k": 5,
  "source_type": "alert"
}
```

# Important Free Edition networking note

Free Edition restricts outbound internet to trusted domains unless the account has
outbound internet access enabled (for eligible users this can be unlocked through
LinkedIn verification).

This project needs outbound HTTPS to:

- `api.weather.gov` for weather data
- `nominatim.openstreetmap.org` only when city/state strings require geocoding
- Hugging Face model hosting on the first load of `all-MiniLM-L6-v2`

If city geocoding is blocked, use the latitude/longitude request shown above.

If the Hugging Face model download is blocked, either enable outbound internet in
your Free Edition account or place a previously downloaded SentenceTransformer
model directory with the app and set `WEATHER_EMBEDDING_MODEL_PATH` to that local
directory. The code supports both a Hugging Face model ID and a local model path.

# Verification SQL

```sql
SELECT
  source_type,
  COUNT(*)
FROM weather_documents
GROUP BY source_type;

SELECT COUNT(*) FROM weather_embeddings;

SELECT
  d.location,
  d.headline,
  e.chunk_index,
  LEFT(e.chunk_text, 120)
FROM weather_embeddings e
JOIN weather_documents d
  ON d.id = e.document_id
ORDER BY e.created_at DESC
LIMIT 10;
```

# Known limitations / improvements

1. NWS only covers the United States and its territories.
2. City/state geocoding adds a second external service; coordinate input is simpler.
3. Free Edition outbound internet restrictions can affect the NWS/geocoder/model download.
4. The app uses CPU inference, which is sufficient for MiniLM and small homework batches.
5. The included scheduled job uses the same native-password secret as the App. A
   production deployment should prefer a managed Lakebase database resource with
   automatic OAuth credential rotation.


## Browser UI

The Databricks App now serves a dashboard at `/`. It provides:

- pipeline statistics from `/weather/stats`
- coordinate-based NWS synchronization through `/weather/sync`
- semantic retrieval through `/weather/search`
- recent Lakebase document inspection through `/weather/documents`

The interface uses local files under `templates/` and `static/`; there are no CDN dependencies. Part 2 remains a Databricks Job: run `notebooks/ingest_weather_embeddings.py` after syncing and before searching.
