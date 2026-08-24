"""Autonomous tests for agent.path_utils — no network, no .env, no OpenAI."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.path_utils import (
    WorkspacePathError,
    is_allowed_write_extension,
    resolve_workspace_path,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    """Return a temporary workspace directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_simple_relative_path_allowed(workspace: Path):
    """A simple relative path like 'notes.txt' is allowed."""
    resolved = resolve_workspace_path("notes.txt", workspace)
    assert resolved == (workspace / "notes.txt").resolve()


def test_subdir_relative_path_allowed(workspace: Path):
    """A nested relative path like 'subdir/todo.md' is allowed."""
    resolved = resolve_workspace_path("subdir/todo.md", workspace)
    assert resolved == (workspace / "subdir" / "todo.md").resolve()


def test_absolute_path_rejected(workspace: Path):
    """Absolute paths are rejected."""
    with pytest.raises(WorkspacePathError):
        resolve_workspace_path("C:\\Users\\test\\secret.txt", workspace)


def test_parent_traversal_rejected(workspace: Path):
    """Paths containing '..' are rejected."""
    with pytest.raises(WorkspacePathError):
        resolve_workspace_path("../secret.txt", workspace)


def test_allowed_write_extensions():
    """.txt, .md, .json and .csv are allowed for writing."""
    for ext in (".txt", ".md", ".json", ".csv"):
        assert is_allowed_write_extension(Path(f"file{ext}")) is True


def test_forbidden_write_extensions():
    """.env, .py, .ps1, .bat, .cmd and .exe are forbidden for writing."""
    for ext in (".env", ".py", ".ps1", ".bat", ".cmd", ".exe"):
        assert is_allowed_write_extension(Path(f"file{ext}")) is False
