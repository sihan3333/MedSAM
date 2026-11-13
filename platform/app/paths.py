from pathlib import Path


class PathEscape(Exception):
    pass


def resolve_data_path(data_root: Path, relative_path: str) -> Path:
    if (
        not relative_path
        or "\\" in relative_path
        or relative_path.startswith("/")
        or (len(relative_path) > 1 and relative_path[1] == ":")
    ):
        raise PathEscape(relative_path)
    root = data_root.resolve()
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise PathEscape(relative_path)
    return candidate
