# ============================================================
# database.py — Async SQLAlchemy Database Setup
# Uses SQLite with aiosqlite for async access
# ============================================================

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from config import settings


# Create the async engine (connect_args only applicable for SQLite)
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,          # Log SQL statements when in debug mode
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
)

# Session factory — use this to get DB sessions in route handlers
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy ORM models.
    Import and use this in models/*.py files.
    """
    pass


async def init_db():
    """
    Initialize the database — create all tables if they don't exist.
    Called during application startup.
    """
    # Import all models so SQLAlchemy registers them before create_all
    from models import plant, prediction, weather  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db():
    """
    FastAPI dependency that provides a database session.
    Usage: db: AsyncSession = Depends(get_db)
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
