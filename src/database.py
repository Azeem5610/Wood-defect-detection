"""PostgreSQL engine and SQLAlchemy session setup."""

import importlib.util
import os
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class Base(DeclarativeBase):
    pass


def normalize_database_url(url: str) -> str:
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]

    parsed = urlparse(url)
    query_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k != "channel_binding"
    ]

    # On Windows where libpq may lack SNI, pass Neon's endpoint ID explicitly.
    # On Linux (e.g., Render), libpq sends SNI natively and rejects a mismatched option.
    hostname = parsed.hostname or ""
    if (
        sys.platform == "win32"
        and hostname.endswith(".neon.tech")
        and not any(k == "options" for k, _ in query_params)
    ):
        endpoint_id = hostname.split(".")[0]
        if endpoint_id.endswith("-pooler"):
            endpoint_id = endpoint_id[: -len("-pooler")]
        query_params.append(("options", f"endpoint={endpoint_id}"))

    url = urlunparse(parsed._replace(query=urlencode(query_params)))

    if url.startswith("postgresql://"):
        if importlib.util.find_spec("psycopg") is not None:
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        elif importlib.util.find_spec("psycopg2") is not None:
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


DATABASE_URL = os.getenv("DATABASE_URL")
engine = (
    create_engine(normalize_database_url(DATABASE_URL), pool_pre_ping=True)
    if DATABASE_URL
    else None
)
SessionLocal = (
    sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    if engine is not None
    else None
)


def initialize_database() -> None:
    if engine is None:
        raise RuntimeError("DATABASE_URL is not set. Configure it in the project .env file.")

    # Import models here so their tables are registered with Base.metadata.
    from . import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    if "inspections" not in inspector.get_table_names():
        return

    existing_cols = {col["name"] for col in inspector.get_columns("inspections")}
    binary_type = "BYTEA" if engine.dialect.name == "postgresql" else "BLOB"
    migrations = {
        "original_image_bytes": f"ALTER TABLE inspections ADD COLUMN original_image_bytes {binary_type}",
        "annotated_image_bytes": f"ALTER TABLE inspections ADD COLUMN annotated_image_bytes {binary_type}",
        "is_sample": "ALTER TABLE inspections ADD COLUMN is_sample BOOLEAN NOT NULL DEFAULT FALSE",
    }

    with engine.begin() as connection:
        for col_name, ddl in migrations.items():
            if col_name not in existing_cols:
                connection.execute(text(ddl))


def check_database_connection() -> bool:
    if engine is None:
        return False
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return True
