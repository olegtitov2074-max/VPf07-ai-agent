"""Safe workspace path resolution utilities.

Only relative paths inside ``workspace/`` are allowed. Absolute paths,
``..`` traversal and symlinks pointing outside workspace are rejected.
"""

from __future__ import annotations

from pathlib import Path

from agent.config import get_workspace_dir


class WorkspacePathError(Exception):
    """Raised when a path violates workspace safety rules."""


_ALLOWED_WRITE_EXTENSIONS: frozenset[str] = frozenset(
    {".txt", ".md", ".json", ".csv"}
)


def resolve_workspace_path(
    relative_path: str,
    workspace_dir: Path | None = None,
) -> Path:
    """Resolve *relative_path* inside the workspace directory.

    Parameters
    ----------
    relative_path:
        A relative path (e.g. ``"notes.txt"`` or ``"subdir/todo.md"``).
    workspace_dir:
        Optional workspace root override (used in tests).

    Returns
    -------
    Path
        The resolved absolute path inside workspace.

    Raises
    ------
    WorkspacePathError
        If the path is absolute, contains ``..``, resolves outside
        workspace, or involves a symlink.
    """
    if workspace_dir is None:
        workspace_dir = get_workspace_dir()

    workspace_resolved = workspace_dir.resolve()
    p = Path(relative_path)

    # Reject absolute paths
    if p.is_absolute():
        raise WorkspacePathError("Абсолютные пути запрещены.")

    # Reject ".." components explicitly
    if ".." in p.parts:
        raise WorkspacePathError("Выход за пределы workspace запрещён.")

    # Resolve the full path
    full_path = (workspace_dir / relative_path).resolve()

    # Ensure it stays within workspace
    try:
        full_path.relative_to(workspace_resolved)
    except ValueError:
        raise WorkspacePathError(
            "Путь выходит за пределы workspace."
        ) from None

    # Reject symlinks on the target or any parent inside workspace
    if full_path.is_symlink():
        raise WorkspacePathError("Символьные ссылки запрещены.")

    current = full_path.parent
    while current != workspace_resolved and current != current.parent:
        if current.is_symlink():
            raise WorkspacePathError("Символьные ссылки запрещены.")
        current = current.parent

    return full_path


def ensure_workspace_parent(path: Path) -> None:
    """Create parent directories for *path* (for future file writes).

    The path must already be resolved inside workspace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)


def is_allowed_write_extension(path: Path) -> bool:
    """Return ``True`` if *path* has a safe write extension.

    Allowed: ``.txt``, ``.md``, ``.json``, ``.csv``.
    """
    return path.suffix.lower() in _ALLOWED_WRITE_EXTENSIONS
