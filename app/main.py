"""FastAPI application entrypoint for IntentMatch AI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlmodel import Session

from app.api.routes import router
from app.config import get_settings
from app.db import engine, init_db
from app.services.job_intelligence import seed_job_intelligence
from app.services.seed import seed_curated_demo_jobs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables and seed curated demo jobs on startup."""
    print("[STARTUP] Beginning database initialization...", flush=True)

    init_db()

    print("[STARTUP] Database initialization completed.", flush=True)

    with Session(engine) as session:
        print("[STARTUP] Beginning curated demo job seeding...", flush=True)

        inserted_jobs = seed_curated_demo_jobs(session)

        print(
            f"[STARTUP] Curated demo job seeding completed. Inserted: {inserted_jobs}",
            flush=True,
        )

        print("[STARTUP] Beginning job intelligence seeding...", flush=True)

        inserted_intelligence = seed_job_intelligence(session)

        print(
            f"[STARTUP] Job intelligence seeding completed. Inserted: {inserted_intelligence}",
            flush=True,
        )

    print("[STARTUP] Application initialization completed.", flush=True)

    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
        telemetry={"logs": False},
    )
    application.include_router(router)
    return application


app = create_app()
