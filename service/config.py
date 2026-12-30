"""Configuration loading, dataset profile resolution, and logging setup."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


SUPPORTED_FORMATS = frozenset({"real", "semi_synthetic"})
DATASET_ROOT_ENV_VAR = "PLATE_DATASET_ROOT"
DEFAULT_CONFIG_FILENAME = "config.json"
DEFAULT_ENV_FILENAME = ".env"

SHARED_DATASET_KEYS = (
    "recursive",
    "image_extensions",
    "read_image_size",
    "expected_plate_length",
    "lighting_map",
    "brightness_map",
)

REQUIRED_DATASET_KEYS = (
    "format",
    "image_dirs",
    "manifest_filename",
    "log_filename",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "recursive": True,
    "image_extensions": [".png", ".jpg", ".jpeg"],
    "read_image_size": True,
    "expected_plate_length": 7,
    "lighting_map": {"l": "light", "d": "dark"},
    "brightness_map": {"n": "normal", "b": "bright"},
    "datasets": {
        "real": {
            "format": "real",
            "domain": "real",
            "image_dirs": ["data/crops/real"],
            "manifest_filename": "data/crops/manifests/manifest_real.csv",
            "log_filename": "data/crops/manifests/logs/build_real.log",
        },
        "semi_synthetic": {
            "format": "semi_synthetic",
            "domain": "semi_synthetic",
            "image_dirs": ["data/crops/semi_synthetic"],
            "manifest_filename": "data/crops/manifests/manifest_semi_synthetic.csv",
            "log_filename": "data/crops/manifests/logs/build_semi_synthetic.log",
        },
    },
}


def load_dotenv(env_path: Path) -> dict[str, str]:
    """Load simple KEY=VALUE entries from a .env file without mutating os.environ."""
    if not env_path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def load_or_create_config(
    script_dir: Path, config_path: Path | None = None
) -> tuple[dict[str, Any], bool]:
    """Load config.json (or a custom path) or create a template file if missing."""
    target_path = (
        config_path if config_path is not None else script_dir / DEFAULT_CONFIG_FILENAME
    )
    if not target_path.exists():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8"
        )
        return json.loads(json.dumps(DEFAULT_CONFIG)), True

    with target_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    merged = {**DEFAULT_CONFIG, **config}
    if "datasets" in config:
        merged["datasets"] = config["datasets"]
    return merged, False


def resolve_dataset_root(
    config: dict[str, Any],
    script_dir: Path,
    cli_dataset_root: Path | None = None,
    env_dataset_root: str | None = None,
    dotenv_dataset_root: str | None = None,
) -> Path:
    """Resolve dataset_root with precedence: CLI > OS env > .env > config JSON."""
    if cli_dataset_root is not None:
        return Path(cli_dataset_root).expanduser().resolve()

    if env_dataset_root is not None and env_dataset_root.strip():
        return Path(env_dataset_root.strip()).expanduser().resolve()

    if dotenv_dataset_root is not None and dotenv_dataset_root.strip():
        return Path(dotenv_dataset_root.strip()).expanduser().resolve()

    root_cfg = config.get("dataset_root")
    if not root_cfg:
        root_cfg = config.get("project_root")
    if not root_cfg or not str(root_cfg).strip():
        raise ValueError(
            "dataset_root is not configured. Pass --dataset-root, set "
            f"{DATASET_ROOT_ENV_VAR} (in environment or .env), or define "
            "'dataset_root' in config."
        )

    dataset_root = Path(str(root_cfg).strip()).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (script_dir / dataset_root).resolve()
    else:
        dataset_root = dataset_root.resolve()
    return dataset_root


resolve_project_root = resolve_dataset_root


def resolve_path_under_root(raw_path: str | Path, dataset_root: Path) -> Path:
    """Resolve a path relative to dataset_root when not absolute."""
    path = Path(raw_path)
    if not path.is_absolute():
        path = dataset_root / path
    return path.resolve()


def resolve_dataset_config(
    config: dict[str, Any], dataset_name: str
) -> dict[str, Any]:
    """Resolve and validate a single dataset profile merged with shared defaults."""
    datasets = config.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("Configuration must define a non-empty 'datasets' mapping.")

    if dataset_name not in datasets:
        available = ", ".join(sorted(datasets.keys()))
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available datasets: {available}."
        )

    profile = datasets[dataset_name]
    if not isinstance(profile, dict):
        raise ValueError(f"Dataset profile '{dataset_name}' must be a JSON object.")

    missing_keys = [key for key in REQUIRED_DATASET_KEYS if not profile.get(key)]
    if missing_keys:
        raise ValueError(
            f"Dataset profile '{dataset_name}' is missing required keys: "
            f"{', '.join(missing_keys)}."
        )

    dataset_format = str(profile["format"])
    if dataset_format not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise ValueError(
            f"Unsupported format '{dataset_format}' for dataset '{dataset_name}'. "
            f"Supported formats: {supported}."
        )

    resolved: dict[str, Any] = {
        key: config[key] for key in SHARED_DATASET_KEYS if key in config
    }
    resolved.update(profile)
    resolved["domain"] = str(profile.get("domain") or dataset_format)
    return resolved


def normalize_extensions(extensions: list[str]) -> list[str]:
    """Normalize configured extensions to lowercase with a leading dot."""
    normalized: list[str] = []
    for ext in extensions:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


def close_logger_handlers(logger: logging.Logger) -> None:
    """Close and detach all handlers from a logger."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure file logging for manifest validation and run events."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("build_manifest")
    logger.setLevel(logging.INFO)
    close_logger_handlers(logger)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    return logger
