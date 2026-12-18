from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from .db import make_engine, make_session_factory
from .deps import get_session
from .routers.files import router as files_router
from .routers.jobs import router as jobs_router
from .routers.projects import router as projects_router
from .routers.tasks import router as tasks_router
from .settings import Settings


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI()
    app.state.settings = settings
    app.state.session_factory = make_session_factory(make_engine(settings.database_url))
    app.state.get_session = get_session
    app.include_router(projects_router)
    app.include_router(tasks_router)
    app.include_router(jobs_router)
    app.include_router(files_router)

    @app.get("/")
    def home() -> FileResponse:
        # The page changes with the code; make the browser revalidate it instead
        # of reusing a cached copy after an update.
        return FileResponse(Path(__file__).parent / "static" / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
