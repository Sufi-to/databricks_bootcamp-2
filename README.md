# Weather Intelligence on Databricks Lakebase

A deployable Databricks App that synchronizes US weather forecasts and alerts,
stores normalized documents in Lakebase, generates MiniLM embeddings in a
serverless notebook job, and performs semantic search with pgvector.

## Repository layout

- `app.py` - Flask App and REST endpoints.
- `app.yaml` - Databricks App command and secret-resource mapping.
- `lakebase.py` - validated native-password Lakebase connection helper.
- `weather_client.py` - Weather.gov and geocoding client.
- `weather_embeddings.py` - chunking and embedding utilities.
- `notebooks/ingest_weather_embeddings.py` - Databricks ingestion notebook.
- `databricks.yml` and `resources/` - optional Workflow bundle definition.
- `setup_secrets.py` - one-time secret bootstrap utility.
- `README_WEATHER.md` - schema and API details.

## Prerequisites

1. A Databricks Free Edition workspace with Lakebase.
2. A native Postgres password role, not an OAuth token.
3. A connection URL ending in `?sslmode=require`.
4. Outbound internet access for Weather.gov and the Hugging Face model download.

The connection URL must have this shape:

```text
postgresql://ROLE:URL_ENCODED_PASSWORD@HOST:5432/databricks_postgres?sslmode=require
```

Generated Lakebase OAuth credentials expire after one hour and are rejected by
this project with an actionable error.

## One-time setup

Clone this repository into a Databricks Git folder. From a Python notebook in the
repository, run:

```python
from setup_secrets import main
main()
```

Paste the native-password URL when prompted. The script stores it as:

```text
scope: database
key:   lakebase-url
```

In the Lakebase SQL Editor, enable pgvector once if needed:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

## Deploy the App

1. Open **Databricks Apps** and create a **Custom app**.
2. Select this Git folder as the source.
3. Under **App resources**, add **Secret**.
4. Select `database/lakebase-url`, choose **Can read**, and set the resource key
   to `lakebase_url`.
5. Review the authorization and click **Deploy**.

Databricks installs `requirements.txt`, resolves `LAKEBASE_URL` through
`valueFrom: lakebase_url`, and runs `python app.py`.

Verify these endpoints after deployment:

```text
GET /healthz
GET /weather/stats
```

`/healthz` checks the process. `/weather/stats` also verifies Lakebase access.

## Sync and embed weather data

Use the browser UI to synchronize one or more locations. Coordinates avoid the
optional public geocoder.

Then open `notebooks/ingest_weather_embeddings.py`, attach serverless compute,
and click **Run all**. The default widgets process up to 500 new or changed
documents with an embedding batch size of 32.

The notebook is self-contained: it installs its packages, reads
`database/lakebase-url`, prepares pgvector tables, embeds changed documents, and
verifies the resulting rows. Its run identity must be allowed to read the
`database` secret scope.

## Optional scheduled Workflow

The repository includes a paused daily serverless job definition. With the
Databricks CLI authenticated to the workspace:

```bash
databricks bundle validate --profile <profile>
databricks bundle deploy --profile <profile>
databricks bundle run weather_embeddings_job --profile <profile>
```

After the manual run succeeds, change `pause_status` in
`resources/weather_embeddings_job.yml` from `PAUSED` to `UNPAUSED` and redeploy.

## Local development

Set `LAKEBASE_URL` from `.env.example`, install dependencies, and start Flask:

```bash
python -m pip install -r requirements.txt
export LAKEBASE_URL='postgresql://...?...sslmode=require'
python app.py
```

Never commit `.env`, a connection URL, or a generated OAuth token.
