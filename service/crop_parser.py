"""Filename parsing, metadata validation, and image dimension reading."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np


SOURCE_STEM_RE = re.compile(
    r"^(?:(?P<prefix>[^_]+)_)?(?P<video_name>[^_]+\.[A-Za-z0-9]+)_"
    r"(?P<h>\d{2})-(?P<m>\d{2})-(?P<s>\d{2})\.(?P<ms>\d{3})$"
)


def _ext_pattern(extensions: list[str]) -> str:
    return "|".join(re.escape(ext.lstrip(".")) for ext in extensions)


def build_real_filename_regex(extensions: list[str]) -> re.Pattern[str]:
    """Compile the anchored crop filename regex for real crops."""
    return re.compile(
        rf"^(\d{{12}})_(\d+)_(.+)_([ld])_([nb])_(.+)_(\d)_(.)\.((?i:{_ext_pattern(extensions)}))$"
    )


build_filename_regex = build_real_filename_regex


def build_semi_synthetic_filename_regex(extensions: list[str]) -> re.Pattern[str]:
    """Compile the anchored crop filename regex for semi-synthetic crops."""
    return re.compile(
        rf"^(?P<session>[^_]+)_(?P<camera>[^_](?:.*[^_])?)_(?P<seq>\d+)_(?P<char>[^_])\.((?i:{_ext_pattern(extensions)}))$"
    )


def build_filename_regex_for_format(
    dataset_format: str, extensions: list[str]
) -> re.Pattern[str]:
    """Return the compiled filename regex matching the configured dataset format."""
    if dataset_format == "real":
        return build_real_filename_regex(extensions)
    if dataset_format == "semi_synthetic":
        return build_semi_synthetic_filename_regex(extensions)
    raise ValueError(f"Unsupported dataset format: {dataset_format!r}")


def read_image_dimensions(file_path: Path) -> tuple[int, int] | None:
    """Read image height and width safely with non-ASCII paths."""
    try:
        raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    except OSError:
        return None

    if image is None or image.ndim < 2:
        return None
    return int(image.shape[0]), int(image.shape[1])


def _classify_character(char_raw: str) -> tuple[str, str] | None:
    """Normalize a single character label and classify it as letter or digit."""
    label = char_raw.upper()
    if "A" <= label <= "Z":
        return label, "letter"
    if "0" <= label <= "9":
        return label, "digit"
    return None


def _read_optional_dimensions(
    file_path: Path, config: dict[str, Any], logger: logging.Logger
) -> tuple[str, str] | None:
    """Read image dimensions when enabled in config, or return empty strings."""
    if not config.get("read_image_size", True):
        return "", ""

    dims = read_image_dimensions(file_path)
    if dims is None:
        logger.error("Rejected '%s': image file is unreadable.", file_path)
        return None
    return str(dims[0]), str(dims[1])


def validate_and_parse_real_crop(
    file_path: Path,
    rel_path: str,
    filename_re: re.Pattern[str],
    config: dict[str, Any],
    existing_crop_ids: dict[str, str],
    domain: str,
    logger: logging.Logger,
) -> tuple[dict[str, str] | None, str | None]:
    """Validate a single real crop image and build its manifest row."""
    filename = file_path.name
    match = filename_re.match(filename)
    if not match:
        logger.error("Rejected '%s': filename does not match expected pattern.", file_path)
        return None, "invalid_filename_pattern"

    (
        timestamp_str,
        microseconds_str,
        source_stem,
        lighting_code,
        brightness_code,
        full_plate_raw,
        position_str,
        char_raw,
        _ext,
    ) = match.groups()

    crop_id = f"{timestamp_str}_{microseconds_str}"
    if crop_id in existing_crop_ids and existing_crop_ids[crop_id] != rel_path:
        logger.error(
            "Rejected '%s': duplicate crop_id '%s' already assigned to '%s'.",
            file_path,
            crop_id,
            existing_crop_ids[crop_id],
        )
        return None, "duplicate_crop_id"

    stem_match = SOURCE_STEM_RE.match(source_stem)
    if not stem_match:
        logger.error(
            "Rejected '%s': source_stem '%s' does not match expected pattern.",
            file_path,
            source_stem,
        )
        return None, "invalid_source_stem"

    # Warn if the leading 12 digits do not form a valid timestamp, but keep the row.
    try:
        datetime.strptime(timestamp_str, "%y%m%d%H%M%S")
    except ValueError:
        logger.warning(
            "Warning for '%s': leading 12 digits '%s' do not form a valid YYMMDDHHMMSS timestamp.",
            file_path,
            timestamp_str,
        )

    classified = _classify_character(char_raw)
    if classified is None:
        logger.error(
            "Rejected '%s': character '%s' is outside A-Z and 0-9.",
            file_path,
            char_raw,
        )
        return None, "invalid_character"
    label, char_type = classified

    position = int(position_str)
    if position < 1 or position > 7:
        logger.error(
            "Rejected '%s': position '%d' is outside 1..7.",
            file_path,
            position,
        )
        return None, "invalid_position"

    if "_" in full_plate_raw:
        logger.warning(
            "Warning for '%s': underscore found in plate '%s'; replacing with space.",
            file_path,
            full_plate_raw,
        )
    plate_text = full_plate_raw.replace("_", " ").upper()

    expected_plate_length = int(config["expected_plate_length"])
    if len(plate_text) != expected_plate_length:
        logger.warning(
            "Warning for '%s': plate_text '%s' has length %d (expected %d).",
            file_path,
            plate_text,
            len(plate_text),
            expected_plate_length,
        )

    if position - 1 >= len(plate_text) or plate_text[position - 1] != label:
        actual = (
            plate_text[position - 1]
            if position - 1 < len(plate_text)
            else "<out_of_range>"
        )
        logger.error(
            "Rejected '%s': plate_text[%d - 1] == '%s' does not match label '%s'.",
            file_path,
            position,
            actual,
            label,
        )
        return None, "plate_char_mismatch"

    lighting_map: dict[str, str] = config["lighting_map"]
    brightness_map: dict[str, str] = config["brightness_map"]
    if lighting_code not in lighting_map or brightness_code not in brightness_map:
        logger.error(
            "Rejected '%s': unknown lighting/brightness code '%s'/'%s'.",
            file_path,
            lighting_code,
            brightness_code,
        )
        return None, "invalid_lighting_or_brightness"

    dims = _read_optional_dimensions(file_path, config, logger)
    if dims is None:
        return None, "unreadable_image"
    orig_h, orig_w = dims

    video_name = stem_match.group("video_name")
    hours = int(stem_match.group("h"))
    minutes = int(stem_match.group("m"))
    seconds = int(stem_match.group("s"))
    millis = int(stem_match.group("ms"))
    frame_time_seconds = hours * 3600 + minutes * 60 + seconds + millis / 1000.0
    frame_time_str = f"{frame_time_seconds:.3f}"

    row = {
        "crop_id": crop_id,
        "path": rel_path,
        "label": label,
        "char_type": char_type,
        "position": str(position),
        "plate_text": plate_text,
        "source_stem": source_stem,
        "video_name": video_name,
        "frame_time_s": frame_time_str,
        "group_id": f"{video_name}_{plate_text}",
        "frame_index": "0",
        "orig_h": orig_h,
        "orig_w": orig_w,
        "lighting": lighting_map[lighting_code],
        "brightness": brightness_map[brightness_code],
        "domain": domain,
    }
    return row, None


def validate_and_parse_semi_synthetic_crop(
    file_path: Path,
    rel_path: str,
    filename_re: re.Pattern[str],
    config: dict[str, Any],
    existing_crop_ids: dict[str, str],
    domain: str,
    logger: logging.Logger,
) -> tuple[dict[str, str] | None, str | None]:
    """Validate a single semi-synthetic crop image and build its manifest row."""
    filename = file_path.name
    match = filename_re.match(filename)
    if not match:
        logger.error("Rejected '%s': filename does not match expected pattern.", file_path)
        return None, "invalid_filename_pattern"

    session = match.group("session")
    camera = match.group("camera")
    seq = match.group("seq")
    char_raw = match.group("char")

    crop_id = file_path.stem
    if crop_id in existing_crop_ids and existing_crop_ids[crop_id] != rel_path:
        logger.error(
            "Rejected '%s': duplicate crop_id '%s' already assigned to '%s'.",
            file_path,
            crop_id,
            existing_crop_ids[crop_id],
        )
        return None, "duplicate_crop_id"

    try:
        datetime.strptime(session[:10], "%Y-%m-%d")
    except ValueError:
        logger.warning(
            "Warning for '%s': session prefix '%s' does not start with a valid YYYY-MM-DD date.",
            file_path,
            session,
        )

    classified = _classify_character(char_raw)
    if classified is None:
        logger.error(
            "Rejected '%s': character '%s' is outside A-Z and 0-9.",
            file_path,
            char_raw,
        )
        return None, "invalid_character"
    label, char_type = classified

    dims = _read_optional_dimensions(file_path, config, logger)
    if dims is None:
        return None, "unreadable_image"
    orig_h, orig_w = dims

    row = {
        "crop_id": crop_id,
        "path": rel_path,
        "label": label,
        "char_type": char_type,
        "position": "",
        "plate_text": "",
        "source_stem": f"{session}_{camera}_{seq}",
        "video_name": camera,
        "frame_time_s": "",
        "group_id": f"{session}_{camera}",
        "frame_index": "0",
        "orig_h": orig_h,
        "orig_w": orig_w,
        "lighting": "",
        "brightness": "",
        "domain": domain,
    }
    return row, None


def validate_and_parse_crop(
    dataset_format: str,
    file_path: Path,
    rel_path: str,
    filename_re: re.Pattern[str],
    config: dict[str, Any],
    existing_crop_ids: dict[str, str],
    domain: str,
    logger: logging.Logger,
) -> tuple[dict[str, str] | None, str | None]:
    """Dispatch crop validation and parsing by dataset format."""
    if dataset_format == "real":
        return validate_and_parse_real_crop(
            file_path=file_path,
            rel_path=rel_path,
            filename_re=filename_re,
            config=config,
            existing_crop_ids=existing_crop_ids,
            domain=domain,
            logger=logger,
        )
    if dataset_format == "semi_synthetic":
        return validate_and_parse_semi_synthetic_crop(
            file_path=file_path,
            rel_path=rel_path,
            filename_re=filename_re,
            config=config,
            existing_crop_ids=existing_crop_ids,
            domain=domain,
            logger=logger,
        )
    raise ValueError(f"Unsupported dataset format: {dataset_format!r}")
