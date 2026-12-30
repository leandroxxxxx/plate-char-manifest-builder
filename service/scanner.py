"""Filesystem discovery and duplicate filename detection for crop images."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path

from service.config import resolve_path_under_root


@dataclass(frozen=True)
class DiscoveryResult:
    """Result of scanning configured image directories relative to dataset_root."""

    unique_files: dict[str, Path]
    duplicate_files: dict[str, list[Path]]
    outside_root_files: list[Path]
    discovered_rel_paths: set[str]
    total_found: int


def discover_images(
    image_dirs: list[str],
    dataset_root: Path,
    recursive: bool,
    extensions: set[str],
    logger: logging.Logger,
) -> DiscoveryResult:
    """Scan configured directories and compute POSIX paths relative to dataset_root."""
    resolved_root = dataset_root.resolve()
    by_name: dict[str, list[Path]] = defaultdict(list)
    seen_resolved: set[Path] = set()
    total_found = 0

    for raw_dir in image_dirs:
        dir_path = resolve_path_under_root(raw_dir, resolved_root)
        if not dir_path.exists() or not dir_path.is_dir():
            logger.warning(
                "Configured image_dir does not exist or is not a directory: %s",
                dir_path,
            )
            continue

        iterator = dir_path.rglob("*") if recursive else dir_path.iterdir()
        for candidate in iterator:
            if not candidate.is_file() or candidate.suffix.lower() not in extensions:
                continue
            resolved_file = candidate.resolve()
            if resolved_file in seen_resolved:
                continue
            seen_resolved.add(resolved_file)
            total_found += 1
            by_name[resolved_file.name].append(resolved_file)

    unique_files: dict[str, Path] = {}
    duplicate_files: dict[str, list[Path]] = {}
    outside_root_files: list[Path] = []
    discovered_rel_paths: set[str] = set()

    for filename in sorted(by_name):
        paths = sorted(by_name[filename], key=lambda p: str(p))
        if len(paths) > 1:
            duplicate_files[filename] = paths
            for path in paths:
                try:
                    rel_path = path.relative_to(resolved_root).as_posix()
                except ValueError:
                    outside_root_files.append(path)
                else:
                    discovered_rel_paths.add(rel_path)
            continue

        single_path = paths[0]
        try:
            rel_path = single_path.relative_to(resolved_root).as_posix()
        except ValueError:
            outside_root_files.append(single_path)
            continue

        unique_files[rel_path] = single_path
        discovered_rel_paths.add(rel_path)

    return DiscoveryResult(
        unique_files=unique_files,
        duplicate_files=duplicate_files,
        outside_root_files=sorted(outside_root_files, key=lambda p: str(p)),
        discovered_rel_paths=discovered_rel_paths,
        total_found=total_found,
    )
