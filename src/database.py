"""PostgreSQL engine and SQLAlchemy session setup."""

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


class Base(DeclarativeBase):
    pass


DATABASE_URL = os.getenv("DATABASE_URL")
engine = (
    create_engine(DATABASE_URL, pool_pre_ping=True)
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


def check_database_connection() -> bool:
    if engine is None:
        return False
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return True
