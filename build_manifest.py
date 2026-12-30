"""CLI entry point for incremental multi-dataset license-plate crop manifest building."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from service.config import (
    DATASET_ROOT_ENV_VAR,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_ENV_FILENAME,
    close_logger_handlers,
    load_dotenv,
    load_or_create_config,
    normalize_extensions,
    resolve_dataset_config,
    resolve_dataset_root,
    resolve_path_under_root,
    setup_logger,
)
from service.crop_parser import (
    build_filename_regex_for_format,
    validate_and_parse_crop,
)
from service.manifest_store import (
    MANIFEST_COLUMNS,
    backup_manifest,
    empty_manifest,
    find_missing_manifest_paths,
    load_existing_manifest,
    recompute_frame_indices_and_sort,
    write_manifest_atomically,
)
from service.reporting import print_summary
from service.scanner import discover_images


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build or incrementally update dataset manifest CSV files from crop images."
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--dataset",
        metavar="NAME",
        help=f"Name of the dataset profile defined under 'datasets' in {DEFAULT_CONFIG_FILENAME}.",
    )
    target_group.add_argument(
        "--all",
        action="store_true",
        help=f"Process all dataset profiles defined under 'datasets' in {DEFAULT_CONFIG_FILENAME}.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Optional path to config JSON file (defaults to {DEFAULT_CONFIG_FILENAME} next to this script).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Optional root directory containing dataset folders and manifests "
            f"(overrides {DATASET_ROOT_ENV_VAR} in environment/.env and 'dataset_root' in config)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run validation and print the summary without writing manifests or backups.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore the existing manifest, back it up, and rebuild from scratch.",
    )
    parser.add_argument(
        "--report-missing",
        action="store_true",
        help="List manifest rows whose image files no longer exist on disk.",
    )
    return parser.parse_args(argv)


def process_dataset(
    dataset_name: str,
    dataset_cfg: dict[str, Any],
    dataset_root: Path,
    args: argparse.Namespace,
) -> int:
    """Process a single configured dataset profile."""
    manifest_path = resolve_path_under_root(dataset_cfg["manifest_filename"], dataset_root)
    log_path = resolve_path_under_root(dataset_cfg["log_filename"], dataset_root)
    logger = setup_logger(log_path)

    try:
        extensions = normalize_extensions(dataset_cfg["image_extensions"])
        if not extensions:
            logger.error("No valid image_extensions configured for dataset '%s'.", dataset_name)
            print(
                f"Error: image_extensions for dataset '{dataset_name}' is empty.",
                file=sys.stderr,
            )
            return 1

        dataset_format = str(dataset_cfg["format"])
        domain = str(dataset_cfg["domain"])
        filename_re = build_filename_regex_for_format(dataset_format, extensions)
        existing_df = (
            empty_manifest() if args.rebuild else load_existing_manifest(manifest_path)
        )

        discovery = discover_images(
            image_dirs=list(dataset_cfg["image_dirs"]),
            dataset_root=dataset_root,
            recursive=bool(dataset_cfg.get("recursive", True)),
            extensions=set(extensions),
            logger=logger,
        )

        existing_paths = set(existing_df["path"].tolist())
        existing_crop_ids: dict[str, str] = dict(
            zip(existing_df["crop_id"], existing_df["path"])
        )

        rejected_counts: Counter[str] = Counter()
        for dup_name, dup_paths in discovery.duplicate_files.items():
            logger.error(
                "Rejected duplicate filename '%s' found in multiple directories: %s",
                dup_name,
                ", ".join(str(p) for p in dup_paths),
            )
            rejected_counts["duplicate_filename"] += len(dup_paths)

        for outside_path in discovery.outside_root_files:
            logger.error(
                "Rejected '%s': file is outside dataset_root '%s'.",
                outside_path,
                dataset_root,
            )
            rejected_counts["path_outside_dataset_root"] += 1

        already_existing = 0
        new_rows: list[dict[str, str]] = []

        for rel_path, file_path in discovery.unique_files.items():
            if rel_path in existing_paths:
                already_existing += 1
                continue

            row, error_reason = validate_and_parse_crop(
                dataset_format=dataset_format,
                file_path=file_path,
                rel_path=rel_path,
                filename_re=filename_re,
                config=dataset_cfg,
                existing_crop_ids=existing_crop_ids,
                domain=domain,
                logger=logger,
            )
            if row is None:
                rejected_counts[error_reason or "unknown_error"] += 1
                continue

            existing_crop_ids[row["crop_id"]] = row["path"]
            existing_paths.add(row["path"])
            new_rows.append(row)

        if new_rows:
            new_df = pd.DataFrame(new_rows, columns=MANIFEST_COLUMNS)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined_df = existing_df.copy()

        final_df = recompute_frame_indices_and_sort(combined_df)

        missing_paths: list[str] | None = None
        if args.report_missing:
            missing_paths = find_missing_manifest_paths(
                final_df, discovery.discovered_rel_paths, logger
            )

        if not args.dry_run:
            if args.rebuild and manifest_path.exists():
                backup_manifest(manifest_path, logger)

            should_write = (
                not manifest_path.exists()
                or args.rebuild
                or len(new_rows) > 0
                or not final_df.equals(existing_df)
            )
            if should_write:
                write_manifest_atomically(final_df, manifest_path)
                logger.info(
                    "Manifest written to '%s' (dataset=%s, total=%d, added=%d, rejected=%d).",
                    manifest_path,
                    dataset_name,
                    len(final_df),
                    len(new_rows),
                    sum(rejected_counts.values()),
                )
            else:
                logger.info(
                    "No changes detected; manifest '%s' left untouched.",
                    manifest_path,
                )

        print_summary(
            total_found=discovery.total_found,
            already_existing=already_existing,
            added=len(new_rows),
            rejected_counts=rejected_counts,
            final_df=final_df,
            missing_paths=missing_paths,
            dry_run=args.dry_run,
            dataset_name=dataset_name,
            domain=domain,
        )
        return 0
    finally:
        close_logger_handlers(logger)


def main(argv: list[str] | None = None) -> int:
    """Run the incremental multi-dataset manifest builder."""
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    config_path = args.config.resolve() if args.config is not None else None

    config, created_template = load_or_create_config(script_dir, config_path=config_path)
    if created_template:
        target = (
            config_path
            if config_path is not None
            else script_dir / DEFAULT_CONFIG_FILENAME
        )
        print(
            f"Created template config at '{target}'. "
            "Please review 'datasets', then run again."
        )
        return 1

    dotenv_values = load_dotenv(script_dir / DEFAULT_ENV_FILENAME)
    try:
        dataset_root = resolve_dataset_root(
            config,
            script_dir,
            cli_dataset_root=args.dataset_root,
            env_dataset_root=os.environ.get(DATASET_ROOT_ENV_VAR),
            dotenv_dataset_root=dotenv_values.get(DATASET_ROOT_ENV_VAR),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    datasets = config.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        print(
            "Error: configuration must define a non-empty 'datasets' mapping.",
            file=sys.stderr,
        )
        return 1

    selected_names = list(datasets.keys()) if args.all else [args.dataset]
    resolved_profiles: list[tuple[str, dict[str, Any]]] = []
    for name in selected_names:
        try:
            resolved_profiles.append((name, resolve_dataset_config(config, name)))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    exit_code = 0
    for idx, (dataset_name, dataset_cfg) in enumerate(resolved_profiles):
        if idx > 0:
            print()
        result = process_dataset(
            dataset_name=dataset_name,
            dataset_cfg=dataset_cfg,
            dataset_root=dataset_root,
            args=args,
        )
        if result != 0:
            exit_code = result
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
