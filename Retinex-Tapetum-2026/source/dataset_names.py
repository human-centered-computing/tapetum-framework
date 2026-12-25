"""Dosya adlarındaki ışık/rol etiketlerini güvenli biçimde ayırır."""

from pathlib import Path
import re

# Yalnız sınırdaki rol etiketleri temizlenir; orta kısımdaki kimlik korunur.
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
    """Örnek kimliğini koruyarak baştaki/sondaki rol etiketini kaldırır."""
    stem = re.sub(r"[\s_-]+", "_", Path(filename).stem.casefold().strip()).strip("_")
    if not stem:
        raise ValueError("Dosya adında örnek kimliği yok.")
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
