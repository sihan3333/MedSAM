from fastapi import FastAPI

from .db import make_engine, make_session_factory
from .deps import get_session
from .routers.files import router as files_router
from .routers.projects import router as projects_router
from .routers.projects import task_router
from .settings import Settings


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI()
    app.state.settings = settings
    app.state.session_factory = make_session_factory(make_engine(settings.database_url))
    app.state.get_session = get_session
    app.include_router(projects_router)
    app.include_router(task_router)
    app.include_router(files_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
