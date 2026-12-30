# Architecture

Overview of module responsibilities, execution flow, and how to extend the manifest builder.

## Module Responsibilities

| File | Responsibility |
| --- | --- |
| [`build_manifest.py`](../build_manifest.py) | Parses CLI arguments (`--dataset`, `--all`, `--config`, `--dataset-root`, `--dry-run`, `--rebuild`, `--report-missing`) and orchestrates one isolated run per dataset profile via `process_dataset()`. |
| [`service/config.py`](../service/config.py) | Loads or creates structured config JSON (`load_or_create_config`), loads `.env` values without mutating `os.environ` (`load_dotenv`), resolves `dataset_root` (`--dataset-root` > `PLATE_DATASET_ROOT` OS env > `.env` > `config.json` if set) and relative paths, merges shared defaults with per-dataset profiles (`resolve_dataset_config`), validates `SUPPORTED_FORMATS`, and manages logger setup/teardown (`setup_logger`, `close_logger_handlers`). |
| [`service/scanner.py`](../service/scanner.py) | Scans `image_dirs` (recursively when configured), deduplicates overlapping resolved file paths, detects duplicate filenames across directories, isolates files outside `dataset_root`, and returns POSIX relative paths. |
| [`service/crop_parser.py`](../service/crop_parser.py) | Compiles format-specific filename regexes, shares character classification and optional OpenCV dimension reading (`np.fromfile` + `cv2.imdecode`), validates metadata, and dispatches parsing by `dataset_format`. |
| [`service/manifest_store.py`](../service/manifest_store.py) | Owns `MANIFEST_COLUMNS`, loads existing CSVs without type/NA coercion, recomputes ordinal `frame_index` and deterministic sorting, writes atomically via temp file + `os.replace`, creates timestamped `.bak` backups, and reports missing paths. |
| [`service/reporting.py`](../service/reporting.py) | Formats execution summaries by dataset, domain, `char_type`, and `lighting / brightness` (displaying `<none>` for empty values). |

## Per-Dataset Execution Flow

```text
load_or_create_config()
  └─ load_dotenv() + resolve_dataset_root() + resolve_dataset_config()
       └─ process_dataset() [for each selected profile]
            ├─ setup_logger() [closed in finally:]
            ├─ load_existing_manifest() (or empty_manifest() on --rebuild)
            ├─ discover_images() -> unique_files, duplicate_files, outside_root_files
            ├─ skip rows whose rel_path is already in existing_paths
            ├─ validate_and_parse_crop() for each new image
            ├─ pd.concat() + recompute_frame_indices_and_sort()
            ├─ find_missing_manifest_paths() [if --report-missing]
            ├─ backup_manifest() [if --rebuild and not --dry-run]
            ├─ write_manifest_atomically() [if changed and not --dry-run]
            └─ print_summary()
```

## Configuration Structure

`config.json` (tracked) keeps structured shared defaults at top level and dataset-specific settings under `datasets`, while the machine-specific dataset path lives in `.env` (gitignored, copied from `.env.example`), OS environment variables, or CLI arguments.

`dataset_root` resolution precedence is:

1. `--dataset-root PATH` CLI argument
2. `PLATE_DATASET_ROOT` OS environment variable
3. `PLATE_DATASET_ROOT` in `.env` (next to `build_manifest.py`)
4. `dataset_root` (or legacy `project_root`) in `config.json` (resolved relative to the script directory when relative)

If none of the four is set, the CLI exits with status `1` and an error message on `stderr`.

```json
{
  "recursive": true,
  "image_extensions": [".png", ".jpg", ".jpeg"],
  "read_image_size": true,
  "expected_plate_length": 7,
  "lighting_map": {"l": "light", "d": "dark"},
  "brightness_map": {"n": "normal", "b": "bright"},
  "datasets": {
    "real": {
      "format": "real",
      "domain": "real",
      "image_dirs": ["data/crops/real"],
      "manifest_filename": "data/crops/manifests/manifest_real.csv",
      "log_filename": "data/crops/manifests/logs/build_real.log"
    },
    "semi_synthetic": {
      "format": "semi_synthetic",
      "domain": "semi_synthetic",
      "image_dirs": ["data/crops/semi_synthetic"],
      "manifest_filename": "data/crops/manifests/manifest_semi_synthetic.csv",
      "log_filename": "data/crops/manifests/logs/build_semi_synthetic.log"
    }
  }
}
```

Any shared key (`recursive`, `image_extensions`, `read_image_size`, etc.) can be overridden inside an individual dataset profile.

## Adding a New Dataset Format

When a genuinely distinct filename format is introduced:

1. Add the format name to `SUPPORTED_FORMATS` in [`service/config.py`](../service/config.py).
2. Add the regex builder, parser function (emitting all `MANIFEST_COLUMNS` with `""` for unused fields), and dispatch branch in [`service/crop_parser.py`](../service/crop_parser.py).
3. If `frame_index` needs a new ordering rule, update `_frame_sort_key()` in [`service/manifest_store.py`](../service/manifest_store.py).
4. Add a profile entry under `datasets` in `config.json`.
5. Add unit and CLI tests in [`tests/test_manifest_builder.py`](../tests/test_manifest_builder.py).
6. Document the new grammar and field mapping in [`docs/manifest-schema.md`](manifest-schema.md).
