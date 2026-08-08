"""Store the native-password Lakebase URL in a Databricks secret scope."""

from __future__ import annotations

import getpass
from urllib.parse import parse_qs, unquote, urlsplit

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceAlreadyExists


SCOPE = "database"
KEY = "lakebase-url"


def validate_connection_url(value: str) -> str:
    url = value.strip()
    parsed = urlsplit(url)

    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("Expected a postgresql:// connection URL.")
    if not parsed.hostname or not parsed.username or parsed.password is None:
        raise ValueError("The URL must contain a host, role, and password.")
    if not parsed.path.lstrip("/"):
        raise ValueError("The URL must contain a database name.")
    if unquote(parsed.password).startswith("eyJ"):
        raise ValueError(
            "This looks like a temporary OAuth token. Use a native Postgres "
            "password role; generated OAuth credentials expire after one hour."
        )
    if "require" not in parse_qs(parsed.query).get("sslmode", []):
        raise ValueError("The URL must include ?sslmode=require.")

    return url


def main() -> None:
    client = WorkspaceClient()

    try:
        client.secrets.create_scope(scope=SCOPE)
        print(f"Created secret scope {SCOPE!r}.")
    except ResourceAlreadyExists:
        print(f"Secret scope {SCOPE!r} already exists.")

    raw_url = getpass.getpass("Paste the native-password Lakebase URL: ")
    connection_url = validate_connection_url(raw_url)
    client.secrets.put_secret(scope=SCOPE, key=KEY, string_value=connection_url)

    print(f"Stored Lakebase URL as {SCOPE}/{KEY}.")
    print(
        "Next: add this secret to the Databricks App with resource key "
        "'lakebase_url' and Can read permission."
    )


if __name__ == "__main__":
    main()
