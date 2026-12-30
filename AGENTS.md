# AGENTS.md

Concise, tool-independent guide for AI coding agents working in `script-manifest-csv`.

## Purpose

Build and incrementally update unified CSV manifests (`manifest_real.csv`, `manifest_semi_synthetic.csv`) from license-plate character crop images using Python (`pandas`, `opencv-python`, `numpy`) and stdlib `unittest`.

## Repository Map

- `build_manifest.py` — CLI entry point (`--dataset`, `--all`, `--config`, `--dry-run`, `--rebuild`, `--report-missing`) and per-dataset orchestration.
- `service/config.py` — Structured config loading (`config.json`), lightweight `.env` loader (`load_dotenv`), `dataset_root` & profile resolution, extension normalization, logger lifecycle.
- `service/scanner.py` — Recursive image discovery, duplicate filename detection, POSIX relative path calculation.
- `service/crop_parser.py` — Format-specific filename regexes, metadata validation, image dimension reading.
- `service/manifest_store.py` — Canonical schema (`MANIFEST_COLUMNS`), CSV persistence, `frame_index` recomputation, backups, missing-file checks.
- `service/reporting.py` — Console summary formatting.
- `tests/test_manifest_builder.py` — Unit and end-to-end CLI tests using temporary directories and real OpenCV PNGs.
- `config.json` — Tracked structured dataset configuration (no machine-specific paths).
- `.env.example` — Tracked environment template (`.env` is gitignored and holds `PLATE_DATASET_ROOT`).

## Progressive Context Loading

Load only what is relevant to your task:

- **Schema, filename patterns, validation errors, `frame_index`:** read `docs/manifest-schema.md`.
- **Module boundaries, config resolution, adding a new dataset format:** read `docs/architecture.md`.

## Core Invariants

1. **Unified schema:** All domains emit the exact 16 columns in `MANIFEST_COLUMNS`, ending with `domain`. Missing fields for a domain are stored as `""` (never `NaN`; always read with `dtype=str, keep_default_na=False`).
2. **Relative POSIX paths:** The `path` column is always relative to `dataset_root` using `/` separators. Files outside `dataset_root` are rejected (`path_outside_dataset_root`).
3. **Safe persistence:** Manifest writes must go through `write_manifest_atomically()`. `--rebuild` creates a timestamped backup before overwriting. `--dry-run` writes no manifests or backups.
4. **Domain-safe `frame_index`:** `recompute_frame_indices_and_sort()` must support both `frame_time_s` (`real`) and empty `frame_time_s` with numeric trailing sequence in `source_stem` (`semi_synthetic`).
5. **Resource cleanup:** Always close logging handlers via `close_logger_handlers()` after each dataset run (especially under `--all` and tests).

## Verification

Before reporting completion on code changes, run:

```bash
.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -v
.venv/bin/python build_manifest.py --all --dry-run
```

## Living Documentation

Update `docs/manifest-schema.md` or `docs/architecture.md` in the same change whenever you modify:

- `MANIFEST_COLUMNS`, filename regexes, validation rules, or rejection codes.
- CLI flags, `config.json` / `.env` structure, or module responsibilities.
- Supported dataset formats.
