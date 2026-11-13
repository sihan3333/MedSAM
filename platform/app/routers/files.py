from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from ..paths import PathEscape, resolve_data_path

router = APIRouter(prefix="/api/files", tags=["files"])

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


@router.get("/{relative_path:path}")
def read_file(relative_path: str, request: Request) -> FileResponse:
    try:
        path = resolve_data_path(Path(request.app.state.settings.data_root), relative_path)
    except PathEscape as exc:
        raise HTTPException(status_code=404, detail="file not found") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"))
