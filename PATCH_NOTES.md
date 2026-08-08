# Using these files with the existing reference repository

Your existing repository contains Massive/news functionality. This package is a
weather-focused, standalone deployment that completes the homework.

If you want to keep every existing stock/news endpoint instead of deploying this as
a separate app:

1. Copy these NEW files into the reference repo:
   - `weather_client.py`
   - `weather_embeddings.py`
   - `ingest_weather_embeddings.py`
   - `notebooks/ingest_weather_embeddings.py`
   - `sql/01_weather_schema.sql`
   - `README_WEATHER.md`

2. Merge the weather helpers from this `lakebase.py` into your current `lakebase.py`.
   The provided version is intentionally compatible with the existing
   `database/lakebase-url` secret convention.

3. Merge these routes/helpers from this `app.py` into your existing `app.py`:
   - `_upsert_weather_documents`
   - `POST /weather/sync`
   - `POST /weather/search`
   - optional `GET /weather/documents`
   - optional `GET /weather/stats`

4. Add these packages to the existing `requirements.txt`:
   - `sentence-transformers==5.6.1`
   - `numpy>=1.26,<3`

5. Add the weather environment variables from this `app.yaml` to the existing one.

For a homework submission where only the weather pipeline is graded, deploying the
standalone package is simpler and removes unrelated Massive API dependencies.
