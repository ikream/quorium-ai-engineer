# app/database.py
import os
from pathlib import Path
import logging

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker, declarative_base

logger = logging.getLogger(__name__)

# ---------- CONFIGURATION BDD ----------
# Prefer explicit env DATABASE_URL (e.g. postgres in docker-compose).
# If not provided, fallback to a local sqlite async DB for development.
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = data_dir / "rag_chat.db"
    DATABASE_URL = f"sqlite+aiosqlite:///{sqlite_path}"
    logger.info("No DATABASE_URL set, falling back to sqlite at %s", sqlite_path)
else:
    logger.info("Using DATABASE_URL from environment")

# ---------- ENGINE ASYNCHRONE ----------
# echo controlled via env for easier debugging
SQL_ECHO = os.getenv("SQL_ECHO", "0") in ("1", "true", "True")
# create engine with reasonable defaults; pool_pre_ping helps detect dead connections
# For sqlite+aiosqlite connect_args={'check_same_thread': False} is harmless and needed for sync drivers
connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_async_engine(
    DATABASE_URL,
    echo=SQL_ECHO,
    pool_pre_ping=True,
    connect_args=connect_args
)

# ---------- SESSION ASYNCHRONE ----------
AsyncSessionLocal = sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# ---------- BASE DES MODELES ----------
Base = declarative_base()

# ---------- DEPENDENCY POUR FASTAPI ----------
async def get_db():
    """
    Dependency for FastAPI: yields an async session.
    Usage in endpoints:
        async def endpoint(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            # session closed by context manager, keep explicit for clarity
            await session.close()

# ---------- FONCTION UTILE POUR CREER LES TABLES ----------
async def init_db():
    """
    Create all tables defined via Base.metadata.create_all.
    Call this at app startup (inside lifespan) once DB is reachable.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

# ---------- FALLBACK: basculer vers sqlite si Postgres indisponible ----------
def switch_to_sqlite(fallback_path: str | None = None):
    """
    Reconfigure module-level engine and sessionmaker to use a local sqlite file.
    Call this at runtime if the configured DATABASE_URL (Postgres) cannot be reached.
    """
    global DATABASE_URL, engine, AsyncSessionLocal, connect_args

    data_dir = Path(os.getenv("DATA_DIR", "./data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = Path(fallback_path) if fallback_path else data_dir / "rag_chat_fallback.db"

    DATABASE_URL = f"sqlite+aiosqlite:///{sqlite_path}"
    connect_args_local = {"check_same_thread": False}

    logger.warning("⚠️ Falling back to sqlite DB at %s", sqlite_path)

    # Recreate engine and session factory pointing to sqlite
    engine = create_async_engine(
        DATABASE_URL,
        echo=SQL_ECHO,
        pool_pre_ping=True,
        connect_args=connect_args_local
    )

    AsyncSessionLocal = sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False
    )
