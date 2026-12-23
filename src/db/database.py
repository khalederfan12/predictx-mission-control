"""SQLite database engine, session factory, and initialization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "predictx.db"


class Base(DeclarativeBase):
    """Declarative base for all PredictX operational tables."""


_ENGINE: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_database_url() -> str:
    env_url = os.getenv("PREDICTX_DB_URL")
    if env_url:
        return env_url
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def get_engine(db_url: str | None = None) -> Engine:
    global _ENGINE, _SessionLocal
    url = db_url or get_database_url()
    if _ENGINE is None or (db_url is not None and str(_ENGINE.url) != url):
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _ENGINE = create_engine(url, connect_args=connect_args, future=True)
        _SessionLocal = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False, future=True)
    return _ENGINE


def SessionLocal() -> Session:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


def init_db(db_url: str | None = None) -> Engine:
    """Create all operational tables if they do not exist."""
    import src.db.models  # noqa: F401  # ensure models are registered on Base.metadata

    eng = get_engine(db_url=db_url)
    Base.metadata.create_all(bind=eng)
    return eng


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
