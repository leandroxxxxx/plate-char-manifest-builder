"""Manifest CSV persistence, frame indexing, backups, and missing-file checks."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile

import pandas as pd


MANIFEST_COLUMNS = [
    "crop_id",
    "path",
    "label",
    "char_type",
    "position",
    "plate_text",
    "source_stem",
    "video_name",
    "frame_time_s",
    "group_id",
    "frame_index",
    "orig_h",
    "orig_w",
    "lighting",
    "brightness",
    "domain",
]

TRAILING_SEQ_RE = re.compile(r"_(\d+)$")


def empty_manifest() -> pd.DataFrame:
    """Return an empty manifest DataFrame with the canonical schema."""
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def load_existing_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load an existing manifest.csv without automatic NA or numeric coercion."""
    if not manifest_path.exists():
        return empty_manifest()

    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MANIFEST_COLUMNS].copy()


def _frame_sort_key(
    frame_time_str: str, source_stem: str
) -> tuple[int, float | int | str] | None:
    """Build a comparable per-group sort key for frame indexing."""
    cleaned_time = frame_time_str.strip()
    if cleaned_time:
        return (0, float(cleaned_time))

    cleaned_stem = source_stem.strip()
    if cleaned_stem:
        match = TRAILING_SEQ_RE.search(cleaned_stem)
        if match:
            return (1, int(match.group(1)))
        return (2, cleaned_stem)

    return None


def recompute_frame_indices_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute 0-based ordinal frame_index per group_id and sort by crop_id."""
    if df.empty:
        return empty_manifest()

    result = df.copy()
    row_keys: list[tuple[int, float | int | str] | None] = [
        _frame_sort_key(frame_time_str, source_stem)
        for frame_time_str, source_stem in zip(
            result["frame_time_s"], result["source_stem"]
        )
    ]

    group_keys: dict[str, set[tuple[int, float | int | str]]] = defaultdict(set)
    for group_id, key in zip(result["group_id"], row_keys):
        if key is not None:
            group_keys[group_id].add(key)

    rank_lookup: dict[tuple[str, tuple[int, float | int | str]], str] = {}
    for group_id, keys in group_keys.items():
        for idx, key in enumerate(sorted(keys)):
            rank_lookup[(group_id, key)] = str(idx)

    result["frame_index"] = [
        "" if key is None else rank_lookup[(group_id, key)]
        for group_id, key in zip(result["group_id"], row_keys)
    ]

    result = result.sort_values(by=["crop_id", "path"], kind="mergesort").reset_index(
        drop=True
    )
    return result[MANIFEST_COLUMNS]


def write_manifest_atomically(df: pd.DataFrame, manifest_path: Path) -> None:
    """Write manifest CSV to a temporary file and atomically replace the target."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{manifest_path.stem}_",
        suffix=".tmp",
        dir=str(manifest_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, manifest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def backup_manifest(manifest_path: Path, logger: logging.Logger) -> Path:
    """Create a timestamped backup of an existing manifest before rebuilding."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = manifest_path.with_name(f"{manifest_path.name}.{timestamp}.bak")
    shutil.copy2(manifest_path, backup_path)
    logger.info("Created manifest backup at '%s'.", backup_path)
    return backup_path


def find_missing_manifest_paths(
    df: pd.DataFrame,
    discovered_paths: set[str],
    logger: logging.Logger,
) -> list[str]:
    """Identify manifest relative POSIX paths that no longer exist on disk."""
    missing_paths = sorted(
        path_val
        for path_val in df["path"].tolist()
        if path_val not in discovered_paths
    )
    for missing_path in missing_paths:
        logger.warning("Manifest entry missing on disk: '%s'", missing_path)
    return missing_paths