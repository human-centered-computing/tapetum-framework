"""Safely separates lighting and role labels from image filenames."""

from pathlib import Path
import re

# Remove only boundary role labels; preserve identifiers in the middle.
_PAIR_LABELS = (
    "low_light", "lowlight", "normal_light", "well_exposed",
    "ground_truth", "groundtruth", "reference", "target",
    "normal", "input", "bright", "dark", "high", "low", "image", "img", "gt",
)
_LABELS = "|".join(re.escape(label) for label in _PAIR_LABELS)
_PREFIX = re.compile(r"^(?:" + _LABELS + r")_+")
_SUFFIX = re.compile(r"_+(?:" + _LABELS + r")$")
_ATTACHED_NUMBER = re.compile(r"^(?:" + _LABELS + r")(\d+)$")


def normalized_stem(filename: str) -> str:
    """Removes leading and trailing role labels while preserving the sample identifier."""
    stem = re.sub(r"[\s_-]+", "_", Path(filename).stem.casefold().strip()).strip("_")
    if not stem:
        raise ValueError("The filename contains no sample identifier.")
    original = stem
    while True:
        candidate = _PREFIX.sub("", stem, count=1)
        candidate = _SUFFIX.sub("", candidate, count=1)
        candidate = _ATTACHED_NUMBER.sub(r"\1", candidate, count=1)
        candidate = candidate.strip("_")
        if not candidate:
            return original
        if candidate == stem:
            return stem
        stem = candidate


def normalized_index(paths):
    """Index raw, not already-standardized names; reject ambiguous role keys."""
    result = {}
    for path in paths:
        key = normalized_stem(str(path))
        if key in result:
            raise ValueError(f"Duplicate normalized sample key {key!r}: {result[key]!s}, {path!s}")
        result[key] = path
    return result
