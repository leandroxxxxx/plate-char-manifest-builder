# plate-char-dataset Manifest Builder

Incremental CLI tool for building unified CSV manifests from license-plate character crop images across multiple domains (`real` and `semi_synthetic`).

Each domain outputs its own CSV manifest sharing the exact same 16-column schema (including `domain` and POSIX relative `path`), keeping training splits, `--rebuild` cycles, and dataset updates independent while remaining trivially concatenable.

## Expected Directory Layout

```text
plate-char-dataset/
├── data/
│   ├── crops/
│   │   ├── real/                 # Real character crops (scanned recursively)
│   │   ├── semi_synthetic/       # Semi-synthetic crops in session/camera subfolders
│   │   └── manifests/
│   │       ├── manifest_real.csv
│   │       ├── manifest_semi_synthetic.csv
│   │       └── logs/
│   │           ├── build_real.log
│   │           └── build_semi_synthetic.log
│   └── frames/                   # Source frames (not scanned by this tool)
│       ├── real/
│       └── semi_synthetic/
└── script-manifest-csv/          # This repository
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `PLATE_DATASET_ROOT` in `.env` (gitignored) to the root directory containing `data/` and `manifests/`. Structured dataset profiles, extensions, and mapping rules live in the tracked `config.json`.

## Usage

Process a single dataset:

```bash
.venv/bin/python build_manifest.py --dataset real
.venv/bin/python build_manifest.py --dataset semi_synthetic
```

Process all configured datasets:

```bash
.venv/bin/python build_manifest.py --all
# pass dataset root directly via CLI (overrides env var and config):
.venv/bin/python build_manifest.py --all --dataset-root /path/to/plate-char-dataset
# or via the helper script (defaults to --all, forwards extra flags):
./executar.sh
./executar.sh --dataset semi_synthetic --dry-run
```

Useful flags:

- `--dataset-root PATH`: Override the root directory containing `data/` and `manifests/`. Resolution precedence is: `--dataset-root` > `PLATE_DATASET_ROOT` OS environment variable > `.env` > `dataset_root` in `config.json` (if set).
- `--dry-run`: Validate and print summary without writing manifests or backups.
- `--rebuild`: Back up the existing manifest (`*.bak`) and rebuild from scratch.
- `--report-missing`: List manifest entries whose image files no longer exist on disk.
- `--config PATH`: Use an alternate JSON config file instead of `config.json`.

## Verification

Run the automated test suite (treating unclosed file descriptors as errors):

```bash
.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -v
```

Preview processing against the configured workspace without modifying manifests:

```bash
.venv/bin/python build_manifest.py --all --dry-run
```

## Documentation

- [docs/manifest-schema.md](docs/manifest-schema.md) — Canonical CSV schema, filename grammars, validation/rejection rules, and `frame_index` semantics.
- [docs/architecture.md](docs/architecture.md) — Module responsibilities, processing flow, and checklist for adding a new dataset format.
- [AGENTS.md](AGENTS.md) — Concise context guide and invariants for AI coding agents.
