"""Path utilities for the research project."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the repository root."""
    return Path(__file__).resolve().parents[1]


def original_notebook_path() -> Path:
    """Return the preserved coursework notebook path."""
    return project_root() / "notebooks" / "original_submission.ipynb"


def resolve_data_path(filename: str) -> Path:
    """Resolve a dataset path from the repository's data directory."""
    candidate = project_root() / "data" / filename
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find {filename} at {candidate}")


def expected_data_paths() -> dict[str, Path]:
    """Return the resolved paths for the core input datasets."""
    return {
        "main_data": resolve_data_path("data.csv"),
        "risk_free_data": resolve_data_path("RF_data.csv"),
    }
