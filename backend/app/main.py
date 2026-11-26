"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.llm import router as llm_router
from app.api.plans import router as plans_router
from app.api.research import router as research_router
from app.api.router import api_router
from app.core.config import get_settings
from app.database.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize resources on startup and clean up on shutdown."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(api_router, prefix="/api/v1")
    application.include_router(llm_router, prefix="/api")
    application.include_router(research_router, prefix="/api")
    application.include_router(plans_router, prefix="/api")

    return application


app = create_app()
