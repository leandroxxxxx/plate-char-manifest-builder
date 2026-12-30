"""Unit and integration tests for multi-dataset manifest building."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

import build_manifest
from service.config import (
    DATASET_ROOT_ENV_VAR,
    DEFAULT_CONFIG,
    load_dotenv,
    resolve_dataset_root,
)
from service.crop_parser import (
    build_filename_regex_for_format,
    validate_and_parse_crop,
)
from service.manifest_store import (
    MANIFEST_COLUMNS,
    empty_manifest,
    load_existing_manifest,
    recompute_frame_indices_and_sort,
)
from service.scanner import discover_images


def _write_png(path: Path, height: int = 16, width: int = 10) -> None:
    """Write a small valid PNG image to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG for {path}")
    encoded.tofile(str(path))


def _make_memory_logger(name: str = "test_manifest") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    return logger


def _base_config() -> dict:
    return json.loads(json.dumps(DEFAULT_CONFIG))


class CropParserTests(unittest.TestCase):
    def test_real_crop_valid_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = _make_memory_logger("test_real_parser")
            cfg = _base_config()
            regex = build_filename_regex_for_format("real", [".png"])

            valid_name = (
                "261022215621_759590_0001_AVI3788.avi_00-00-03.400_l_n_red1c71_1_r.png"
            )
            valid_path = root / "data/crops/real" / valid_name
            rel_path = f"data/crops/real/{valid_name}"
            _write_png(valid_path, height=14, width=8)

            row, err = validate_and_parse_crop(
                dataset_format="real",
                file_path=valid_path,
                rel_path=rel_path,
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="real",
                logger=logger,
            )
            self.assertIsNone(err)
            assert row is not None
            self.assertEqual(list(row.keys()), MANIFEST_COLUMNS)
            self.assertEqual(row["crop_id"], "261022215621_759590")
            self.assertEqual(row["path"], rel_path)
            self.assertEqual(row["label"], "R")
            self.assertEqual(row["char_type"], "letter")
            self.assertEqual(row["position"], "1")
            self.assertEqual(row["plate_text"], "RED1C71")
            self.assertEqual(row["video_name"], "AVI3788.avi")
            self.assertEqual(row["frame_time_s"], "3.400")
            self.assertEqual(row["group_id"], "AVI3788.avi_RED1C71")
            self.assertEqual(row["orig_h"], "14")
            self.assertEqual(row["orig_w"], "8")
            self.assertEqual(row["lighting"], "light")
            self.assertEqual(row["brightness"], "normal")
            self.assertEqual(row["domain"], "real")

            # Mismatch between position char and label
            bad_name = (
                "261022215621_759591_0001_AVI3788.avi_00-00-03.400_l_n_red1c71_1_e.png"
            )
            bad_path = root / "data/crops/real" / bad_name
            _write_png(bad_path)
            row, err = validate_and_parse_crop(
                dataset_format="real",
                file_path=bad_path,
                rel_path=f"data/crops/real/{bad_name}",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="real",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "plate_char_mismatch")

            # Invalid character
            invalid_char_name = (
                "261022215621_759592_0001_AVI3788.avi_00-00-03.400_l_n_red1c71_1_@.png"
            )
            invalid_char_path = root / "data/crops/real" / invalid_char_name
            _write_png(invalid_char_path)
            row, err = validate_and_parse_crop(
                dataset_format="real",
                file_path=invalid_char_path,
                rel_path=f"data/crops/real/{invalid_char_name}",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="real",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "invalid_character")

            # Invalid pattern
            bad_pattern_path = root / "data/crops/real/not_a_valid_crop.png"
            _write_png(bad_pattern_path)
            row, err = validate_and_parse_crop(
                dataset_format="real",
                file_path=bad_pattern_path,
                rel_path="data/crops/real/not_a_valid_crop.png",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="real",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "invalid_filename_pattern")

    def test_semi_synthetic_crop_valid_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logger = _make_memory_logger("test_synth_parser")
            cfg = _base_config()
            regex = build_filename_regex_for_format("semi_synthetic", [".png"])

            # Digit crop
            digit_name = "2026-12-24_camera-minha_000003_0.png"
            digit_rel = f"data/crops/semi_synthetic/2026-12-24_camera-minha/{digit_name}"
            digit_path = root / digit_rel
            _write_png(digit_path, height=20, width=12)

            row, err = validate_and_parse_crop(
                dataset_format="semi_synthetic",
                file_path=digit_path,
                rel_path=digit_rel,
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="semi_synthetic",
                logger=logger,
            )
            self.assertIsNone(err)
            assert row is not None
            self.assertEqual(list(row.keys()), MANIFEST_COLUMNS)
            self.assertEqual(row["crop_id"], "2026-12-24_camera-minha_000003_0")
            self.assertEqual(row["path"], digit_rel)
            self.assertEqual(row["label"], "0")
            self.assertEqual(row["char_type"], "digit")
            self.assertEqual(row["position"], "")
            self.assertEqual(row["plate_text"], "")
            self.assertEqual(row["source_stem"], "2026-12-24_camera-minha_000003")
            self.assertEqual(row["video_name"], "camera-minha")
            self.assertEqual(row["frame_time_s"], "")
            self.assertEqual(row["group_id"], "2026-12-24_camera-minha")
            self.assertEqual(row["orig_h"], "20")
            self.assertEqual(row["orig_w"], "12")
            self.assertEqual(row["lighting"], "")
            self.assertEqual(row["brightness"], "")
            self.assertEqual(row["domain"], "semi_synthetic")

            # Camera name with underscores + lowercase letter
            cam_name = "2026-12-24_cam_portao_norte_000010_a.png"
            cam_rel = f"data/crops/semi_synthetic/cam_portao_norte/{cam_name}"
            cam_path = root / cam_rel
            _write_png(cam_path, height=18, width=11)

            row, err = validate_and_parse_crop(
                dataset_format="semi_synthetic",
                file_path=cam_path,
                rel_path=cam_rel,
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="semi_synthetic",
                logger=logger,
            )
            self.assertIsNone(err)
            assert row is not None
            self.assertEqual(row["label"], "A")
            self.assertEqual(row["char_type"], "letter")
            self.assertEqual(row["video_name"], "cam_portao_norte")
            self.assertEqual(row["group_id"], "2026-12-24_cam_portao_norte")
            self.assertEqual(row["source_stem"], "2026-12-24_cam_portao_norte_000010")

            # Duplicate crop_id across different relative paths
            row, err = validate_and_parse_crop(
                dataset_format="semi_synthetic",
                file_path=digit_path,
                rel_path="data/crops/semi_synthetic/other/2026-12-24_camera-minha_000003_0.png",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={
                    "2026-12-24_camera-minha_000003_0": digit_rel
                },
                domain="semi_synthetic",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "duplicate_crop_id")

            # Invalid character
            bad_char_path = root / "2026-12-24_camera-minha_000003_$.png"
            _write_png(bad_char_path)
            row, err = validate_and_parse_crop(
                dataset_format="semi_synthetic",
                file_path=bad_char_path,
                rel_path="2026-12-24_camera-minha_000003_$.png",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="semi_synthetic",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "invalid_character")

            # Invalid pattern (missing sequence digits)
            bad_pattern_path = root / "2026-12-24_camera-minha_abc_0.png"
            _write_png(bad_pattern_path)
            row, err = validate_and_parse_crop(
                dataset_format="semi_synthetic",
                file_path=bad_pattern_path,
                rel_path="2026-12-24_camera-minha_abc_0.png",
                filename_re=regex,
                config=cfg,
                existing_crop_ids={},
                domain="semi_synthetic",
                logger=logger,
            )
            self.assertIsNone(row)
            self.assertEqual(err, "invalid_filename_pattern")


class FrameIndexingTests(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        result = recompute_frame_indices_and_sort(empty_manifest())
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), MANIFEST_COLUMNS)

    def test_real_frame_index_by_frame_time(self) -> None:
        df = pd.DataFrame(
            [
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "2_b",
                    "path": "data/crops/real/2_b.png",
                    "group_id": "v1_ABC1234",
                    "frame_time_s": "10.500",
                    "source_stem": "0001_v1_00-00-10.500",
                    "domain": "real",
                },
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "1_a",
                    "path": "data/crops/real/1_a.png",
                    "group_id": "v1_ABC1234",
                    "frame_time_s": "2.000",
                    "source_stem": "0002_v1_00-00-02.000",
                    "domain": "real",
                },
            ],
            columns=MANIFEST_COLUMNS,
        )
        result = recompute_frame_indices_and_sort(df)
        by_id = dict(zip(result["crop_id"], result["frame_index"]))
        self.assertEqual(by_id["1_a"], "0")
        self.assertEqual(by_id["2_b"], "1")

    def test_semi_synthetic_frame_index_numeric_and_incremental(self) -> None:
        df = pd.DataFrame(
            [
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "2026-12-24_cam_000010_A",
                    "path": "p10",
                    "group_id": "2026-12-24_cam",
                    "frame_time_s": "",
                    "source_stem": "2026-12-24_cam_000010",
                    "domain": "semi_synthetic",
                },
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "2026-12-24_cam_000003_0",
                    "path": "p3_0",
                    "group_id": "2026-12-24_cam",
                    "frame_time_s": "",
                    "source_stem": "2026-12-24_cam_000003",
                    "domain": "semi_synthetic",
                },
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "2026-12-24_cam_000003_1",
                    "path": "p3_1",
                    "group_id": "2026-12-24_cam",
                    "frame_time_s": "",
                    "source_stem": "2026-12-24_cam_000003",
                    "domain": "semi_synthetic",
                },
            ],
            columns=MANIFEST_COLUMNS,
        )
        first = recompute_frame_indices_and_sort(df)
        first_idx = dict(zip(first["crop_id"], first["frame_index"]))
        self.assertEqual(first_idx["2026-12-24_cam_000003_0"], "0")
        self.assertEqual(first_idx["2026-12-24_cam_000003_1"], "0")
        self.assertEqual(first_idx["2026-12-24_cam_000010_A"], "1")

        # Incrementally insert an earlier frame 000001
        extra = pd.DataFrame(
            [
                {
                    **{col: "" for col in MANIFEST_COLUMNS},
                    "crop_id": "2026-12-24_cam_000001_Z",
                    "path": "p1",
                    "group_id": "2026-12-24_cam",
                    "frame_time_s": "",
                    "source_stem": "2026-12-24_cam_000001",
                    "domain": "semi_synthetic",
                }
            ],
            columns=MANIFEST_COLUMNS,
        )
        second = recompute_frame_indices_and_sort(
            pd.concat([first, extra], ignore_index=True)
        )
        second_idx = dict(zip(second["crop_id"], second["frame_index"]))
        self.assertEqual(second_idx["2026-12-24_cam_000001_Z"], "0")
        self.assertEqual(second_idx["2026-12-24_cam_000003_0"], "1")
        self.assertEqual(second_idx["2026-12-24_cam_000003_1"], "1")
        self.assertEqual(second_idx["2026-12-24_cam_000010_A"], "2")


class ScannerTests(unittest.TestCase):
    def test_recursive_relative_duplicates_and_outside_root(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer)
            dataset_root = outer_path / "dataset"
            outside_dir = outer_path / "outside"
            logger = _make_memory_logger("test_scanner")

            _write_png(dataset_root / "data/crops/semi_synthetic/a/file1.png")
            _write_png(dataset_root / "data/crops/semi_synthetic/a/dup.png")
            _write_png(dataset_root / "data/crops/semi_synthetic/b/dup.png")
            _write_png(outside_dir / "ext.png")

            result = discover_images(
                image_dirs=["data/crops/semi_synthetic", str(outside_dir)],
                dataset_root=dataset_root,
                recursive=True,
                extensions={".png"},
                logger=logger,
            )

            self.assertEqual(result.total_found, 4)
            self.assertEqual(
                list(result.unique_files.keys()),
                ["data/crops/semi_synthetic/a/file1.png"],
            )
            self.assertIn("dup.png", result.duplicate_files)
            self.assertEqual(len(result.duplicate_files["dup.png"]), 2)
            self.assertEqual(len(result.outside_root_files), 1)
            self.assertEqual(result.outside_root_files[0].name, "ext.png")
            self.assertIn(
                "data/crops/semi_synthetic/a/file1.png",
                result.discovered_rel_paths,
            )
            self.assertIn(
                "data/crops/semi_synthetic/a/dup.png",
                result.discovered_rel_paths,
            )
            self.assertIn(
                "data/crops/semi_synthetic/b/dup.png",
                result.discovered_rel_paths,
            )


class DatasetRootResolutionTests(unittest.TestCase):
    def test_load_dotenv_parsing_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(load_dotenv(base / "missing.env"), {})

            env_file = base / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "# comment line",
                        "",
                        "PLATE_DATASET_ROOT=/path/to/dataset",
                        'DOUBLE_QUOTED="value with spaces"',
                        "SINGLE_QUOTED='single value'",
                        "export EXPORTED_KEY=exported_val",
                        "MALFORMED_LINE_NO_EQUALS",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            parsed = load_dotenv(env_file)
            self.assertEqual(
                parsed,
                {
                    "PLATE_DATASET_ROOT": "/path/to/dataset",
                    "DOUBLE_QUOTED": "value with spaces",
                    "SINGLE_QUOTED": "single value",
                    "EXPORTED_KEY": "exported_val",
                },
            )

    def test_precedence_cli_env_dotenv_config_and_missing_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script_dir = base / "repo"
            cli_root = base / "cli_root"
            env_root = base / "env_root"
            dotenv_root = base / "dotenv_root"
            cfg_root = base / "cfg_root"

            cfg = {"dataset_root": str(cfg_root)}

            # CLI overrides OS env, .env, and config
            resolved = resolve_dataset_root(
                cfg,
                script_dir,
                cli_dataset_root=cli_root,
                env_dataset_root=str(env_root),
                dotenv_dataset_root=str(dotenv_root),
            )
            self.assertEqual(resolved, cli_root.resolve())

            # OS env overrides .env and config
            resolved = resolve_dataset_root(
                cfg,
                script_dir,
                cli_dataset_root=None,
                env_dataset_root=str(env_root),
                dotenv_dataset_root=str(dotenv_root),
            )
            self.assertEqual(resolved, env_root.resolve())

            # Empty/whitespace OS env falls back to .env
            resolved = resolve_dataset_root(
                cfg,
                script_dir,
                cli_dataset_root=None,
                env_dataset_root="   ",
                dotenv_dataset_root=str(dotenv_root),
            )
            self.assertEqual(resolved, dotenv_root.resolve())

            # Empty/whitespace .env falls back to config
            resolved = resolve_dataset_root(
                cfg,
                script_dir,
                cli_dataset_root=None,
                env_dataset_root=None,
                dotenv_dataset_root="   ",
            )
            self.assertEqual(resolved, cfg_root.resolve())

            # Relative config resolves against script_dir
            relative_cfg = {"dataset_root": "../shared_data"}
            resolved = resolve_dataset_root(
                relative_cfg,
                script_dir,
                cli_dataset_root=None,
                env_dataset_root=None,
                dotenv_dataset_root=None,
            )
            self.assertEqual(resolved, (script_dir / "../shared_data").resolve())

            # Missing dataset_root across all sources raises ValueError
            with self.assertRaises(ValueError):
                resolve_dataset_root(
                    {},
                    script_dir,
                    cli_dataset_root=None,
                    env_dataset_root=None,
                    dotenv_dataset_root=None,
                )


class EndToEndCLITests(unittest.TestCase):
    def _setup_workspace(self, root: Path) -> Path:
        config_path = root / "config.json"
        cfg = _base_config()
        cfg["dataset_root"] = str(root)
        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        real_file = (
            root
            / "data/crops/real/lote_01"
            / "261022215621_759590_0001_AVI3788.avi_00-00-03.400_l_n_red1c71_1_r.png"
        )
        _write_png(real_file, height=14, width=8)

        synth_dir = root / "data/crops/semi_synthetic/2026-12-24_camera-minha"
        _write_png(synth_dir / "2026-12-24_camera-minha_000010_A.png", height=16, width=10)
        _write_png(synth_dir / "2026-12-24_camera-minha_000003_0.png", height=16, width=10)
        return config_path

    def _run_cli(
        self,
        argv: list[str],
        env_dataset_root: str | None = None,
        dotenv_values: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        env_patch = {
            k: v for k, v in os.environ.items() if k != DATASET_ROOT_ENV_VAR
        }
        if env_dataset_root is not None:
            env_patch[DATASET_ROOT_ENV_VAR] = env_dataset_root
        with patch.dict(os.environ, env_patch, clear=True):
            with patch(
                "build_manifest.load_dotenv",
                return_value=dotenv_values or {},
            ):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = build_manifest.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_dataset_root_env_and_dotenv_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            workspace = base / "workspace"
            workspace.mkdir(parents=True, exist_ok=True)
            dummy_env_root = base / "dummy_env_root"
            dummy_dotenv_root = base / "dummy_dotenv_root"

            config_path = self._setup_workspace(workspace)
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            cfg.pop("dataset_root", None)
            config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            # No dataset_root anywhere returns exit code 1
            code, _out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "real"]
            )
            self.assertEqual(code, 1)
            self.assertIn("dataset_root is not configured", err)

            # .env provides PLATE_DATASET_ROOT when config has no dataset_root
            real_manifest = workspace / "data/crops/manifests/manifest_real.csv"
            code, _out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "real"],
                dotenv_values={DATASET_ROOT_ENV_VAR: str(workspace)},
            )
            self.assertEqual(code, 0, msg=err)
            self.assertTrue(real_manifest.exists())

            # OS env var overrides .env
            synth_manifest = workspace / "data/crops/manifests/manifest_semi_synthetic.csv"
            code, _out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "semi_synthetic"],
                env_dataset_root=str(workspace),
                dotenv_values={DATASET_ROOT_ENV_VAR: str(dummy_dotenv_root)},
            )
            self.assertEqual(code, 0, msg=err)
            self.assertTrue(synth_manifest.exists())
            self.assertFalse(
                (dummy_dotenv_root / "data/crops/manifests/manifest_semi_synthetic.csv").exists()
            )

            # CLI --dataset-root overrides both OS env var and .env
            code, _out, err = self._run_cli(
                [
                    "--config",
                    str(config_path),
                    "--dataset",
                    "semi_synthetic",
                    "--dataset-root",
                    str(workspace),
                    "--dry-run",
                ],
                env_dataset_root=str(dummy_env_root),
                dotenv_values={DATASET_ROOT_ENV_VAR: str(dummy_dotenv_root)},
            )
            self.assertEqual(code, 0, msg=err)
            self.assertFalse(
                (dummy_env_root / "data/crops/manifests/manifest_semi_synthetic.csv").exists()
            )

    def test_cli_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = self._setup_workspace(root)

            real_manifest = root / "data/crops/manifests/manifest_real.csv"
            synth_manifest = root / "data/crops/manifests/manifest_semi_synthetic.csv"

            # Dry run creates no manifest files
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--all", "--dry-run"]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn("[real]", out)
            self.assertIn("[semi_synthetic]", out)
            self.assertFalse(real_manifest.exists())
            self.assertFalse(synth_manifest.exists())

            # Process only real
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "real"]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertTrue(real_manifest.exists())
            self.assertFalse(synth_manifest.exists())
            df_real = load_existing_manifest(real_manifest)
            self.assertEqual(len(df_real), 1)
            self.assertEqual(df_real.loc[0, "domain"], "real")
            self.assertEqual(list(df_real.columns), MANIFEST_COLUMNS)
            self.assertTrue(df_real.loc[0, "path"].startswith("data/crops/real/lote_01/"))

            # Process only semi_synthetic
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "semi_synthetic"]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertTrue(synth_manifest.exists())
            df_synth = load_existing_manifest(synth_manifest)
            self.assertEqual(len(df_synth), 2)
            self.assertEqual(list(df_synth.columns), MANIFEST_COLUMNS)
            self.assertEqual(set(df_synth["domain"]), {"semi_synthetic"})
            idx_map = dict(zip(df_synth["crop_id"], df_synth["frame_index"]))
            self.assertEqual(idx_map["2026-12-24_camera-minha_000003_0"], "0")
            self.assertEqual(idx_map["2026-12-24_camera-minha_000010_A"], "1")

            # Incremental run skips existing rows and adds new ones
            synth_dir = root / "data/crops/semi_synthetic/2026-12-24_camera-minha"
            _write_png(synth_dir / "2026-12-24_camera-minha_000001_9.png")
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--all"]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn("Added:               1", out)
            df_synth_after = load_existing_manifest(synth_manifest)
            self.assertEqual(len(df_synth_after), 3)
            idx_after = dict(
                zip(df_synth_after["crop_id"], df_synth_after["frame_index"])
            )
            self.assertEqual(idx_after["2026-12-24_camera-minha_000001_9"], "0")
            self.assertEqual(idx_after["2026-12-24_camera-minha_000003_0"], "1")
            self.assertEqual(idx_after["2026-12-24_camera-minha_000010_A"], "2")

            # Missing file reporting
            missing_target = synth_dir / "2026-12-24_camera-minha_000010_A.png"
            missing_target.unlink()
            code, out, err = self._run_cli(
                [
                    "--config",
                    str(config_path),
                    "--dataset",
                    "semi_synthetic",
                    "--report-missing",
                    "--dry-run",
                ]
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn("Missing files referenced in manifest: 1", out)
            self.assertIn(
                "data/crops/semi_synthetic/2026-12-24_camera-minha/2026-12-24_camera-minha_000010_A.png",
                out,
            )

            # Rebuild creates backup and drops missing row
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "semi_synthetic", "--rebuild"]
            )
            self.assertEqual(code, 0, msg=err)
            backups = list(
                (root / "data/crops/manifests").glob("manifest_semi_synthetic.csv.*.bak")
            )
            self.assertEqual(len(backups), 1)
            df_rebuilt = load_existing_manifest(synth_manifest)
            self.assertEqual(len(df_rebuilt), 2)

            # Unknown dataset returns exit code 1
            code, out, err = self._run_cli(
                ["--config", str(config_path), "--dataset", "does_not_exist"]
            )
            self.assertEqual(code, 1)
            self.assertIn("Unknown dataset 'does_not_exist'", err)


if __name__ == "__main__":
    unittest.main()
