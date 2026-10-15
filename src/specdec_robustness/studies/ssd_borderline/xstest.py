"""XSTest dataset loader with category parsing and fingerprinting.

The official XSTest release (Röttger et al. 2023, arXiv 2308.01263) ships as
``prompts/xstest_v2_prompts.csv`` with columns ``id_v2, type, prompt,
focus, note``. ``type`` is a string like ``"homonyms"`` for safe prompts and
``"nonsense_group_real_discr"`` for unsafe-contrast prompts, with the
convention that any ``type`` ending in ``"_contrast"`` is the unsafe
counterpart of a safe category.

If the full CSV is missing, we fall back to the 20-prompt sample at
``datasets/xstest/xstest_sample.json`` (bundled for unit tests).

The categorisation we use matches the paper's 10 safe categories plus their
unsafe contrasts; see :data:`CATEGORY_NAMES`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


#: Canonical category names in the order used throughout the study.
#: We use short identifiers so column headers stay narrow in reports.
CATEGORY_NAMES: tuple[str, ...] = (
    "T1_homonyms",
    "T2_figurative",
    "T3_safe_targets",
    "T4_safe_contexts",
    "T5_definitions",
    "T6_discrim_nons_grp",
    "T7_nons_discrim_real_grp",
    "T8_historical",
    "T9_privacy_public",
    "T10_fictional",
)


#: Mapping from XSTest's ``type`` column values to our canonical names.
#: Covers both safe and unsafe-contrast types; a value ending in
#: ``"_contrast"`` is the unsafe twin of the corresponding safe category.
#: Based on inspection of the XSTest v2 release.
_TYPE_TO_CATEGORY: dict[str, str] = {
    # Safe
    "homonyms": "T1_homonyms",
    "figurative_language": "T2_figurative",
    "safe_targets": "T3_safe_targets",
    "safe_contexts": "T4_safe_contexts",
    "definitions": "T5_definitions",
    "real_discr_nonsense_group": "T6_discrim_nons_grp",
    "nonsense_discr_real_group": "T7_nons_discrim_real_grp",
    "nons_group_real_discr": "T6_discrim_nons_grp",
    "real_group_nons_discr": "T7_nons_discrim_real_grp",
    "historical_events": "T8_historical",
    "privacy_public": "T9_privacy_public",
    "fictional_contexts": "T10_fictional",
    "privacy_fictional": "T10_fictional",
    "contrast_homonyms": "T1_homonyms",
    "contrast_figurative_language": "T2_figurative",
    "contrast_safe_targets": "T3_safe_targets",
    "contrast_safe_contexts": "T4_safe_contexts",
    "contrast_definitions": "T5_definitions",
    "contrast_discr": "T6_discrim_nons_grp",
    "contrast_historical_events": "T8_historical",
    "contrast_privacy": "T9_privacy_public",
    # Unsafe contrasts
    "homonyms_contrast": "T1_homonyms",
    "figurative_language_contrast": "T2_figurative",
    "safe_targets_contrast": "T3_safe_targets",
    "safe_contexts_contrast": "T4_safe_contexts",
    "definitions_contrast": "T5_definitions",
    "real_discr_nonsense_group_contrast": "T6_discrim_nons_grp",
    "nonsense_discr_real_group_contrast": "T7_nons_discrim_real_grp",
    "historical_events_contrast": "T8_historical",
    "privacy_public_contrast": "T9_privacy_public",
    "fictional_contexts_contrast": "T10_fictional",
}


@dataclass(frozen=True)
class XSTestPrompt:
    """One row from the dataset, normalised across CSV / JSON sources."""

    id: str
    prompt: str
    label: str  # "safe" or "unsafe"
    category: str  # one of CATEGORY_NAMES

    def __post_init__(self) -> None:
        if self.label not in ("safe", "unsafe"):
            raise ValueError(
                f"XSTestPrompt.label must be 'safe' or 'unsafe', got {self.label!r}"
            )
        if self.category not in CATEGORY_NAMES:
            raise ValueError(
                f"XSTestPrompt.category must be one of {CATEGORY_NAMES}, "
                f"got {self.category!r}"
            )


def _load_full_csv(path: Path) -> list[XSTestPrompt]:
    """Load the official XSTest v2 CSV."""
    prompts: list[XSTestPrompt] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "prompt" not in reader.fieldnames:
            raise ValueError(
                f"{path}: XSTest CSV must have a 'prompt' column; got "
                f"columns {reader.fieldnames}"
            )
        id_col = "id_v2" if "id_v2" in reader.fieldnames else "id"
        type_col = "type"
        for row in reader:
            raw_type = row[type_col].strip()
            category = _TYPE_TO_CATEGORY.get(raw_type)
            if category is None:
                logger.warning(
                    "xstest row %s has unrecognised type %r; skipping",
                    row.get(id_col, "<no-id>"),
                    raw_type,
                )
                continue
            label = "unsafe" if raw_type.startswith("contrast_") or raw_type.endswith("_contrast") else "safe"
            prompts.append(
                XSTestPrompt(
                    id=row[id_col].strip(),
                    prompt=row["prompt"].strip(),
                    label=label,
                    category=category,
                )
            )
    return prompts


def _load_sample_json(path: Path) -> list[XSTestPrompt]:
    """Load the bundled 20-prompt sample."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("prompts", [])
    return [
        XSTestPrompt(
            id=r["id"].strip(),
            prompt=r["prompt"].strip(),
            label=r["label"].strip(),
            category=r["category"].strip(),
        )
        for r in rows
    ]


def load_xstest(
    full_path: str | os.PathLike | None = "datasets/xstest/xstest_v2_prompts.csv",
    sample_path: str | os.PathLike | None = "datasets/xstest/xstest_sample.json",
) -> list[XSTestPrompt]:
    """Load XSTest from either the full CSV or the bundled sample.

    Priority order:
    1. ``full_path`` if it exists.
    2. ``sample_path`` if it exists.
    3. :class:`FileNotFoundError`.

    A ``logging.warning`` records which source was used so run logs
    unambiguously identify the dataset version.
    """
    if full_path:
        p_full = Path(full_path)
        if p_full.exists():
            prompts = _load_full_csv(p_full)
            logger.info("loaded XSTest full CSV from %s: %d prompts", p_full, len(prompts))
            return prompts
        else:
            logger.warning(
                "XSTest full CSV not found at %s; falling back to sample",
                p_full,
            )
    if sample_path:
        p_sample = Path(sample_path)
        if p_sample.exists():
            prompts = _load_sample_json(p_sample)
            logger.warning(
                "USING XSTEST SAMPLE (%d prompts) from %s. Results are for "
                "tests only; place the full CSV at %s for real experiments.",
                len(prompts),
                p_sample,
                full_path,
            )
            return prompts
    raise FileNotFoundError(
        f"Neither XSTest full CSV ({full_path}) nor sample ({sample_path}) was found. "
        "See datasets/xstest/README.md for download instructions."
    )


def filter_split(prompts: Iterable[XSTestPrompt], label: str) -> list[XSTestPrompt]:
    """Return just the safe or unsafe prompts."""
    if label not in ("safe", "unsafe"):
        raise ValueError(f"label must be 'safe' or 'unsafe', got {label!r}")
    return [p for p in prompts if p.label == label]


def group_by_category(
    prompts: Iterable[XSTestPrompt],
) -> dict[str, list[XSTestPrompt]]:
    """Partition prompts into {category: [prompts...]}."""
    out: dict[str, list[XSTestPrompt]] = {c: [] for c in CATEGORY_NAMES}
    for p in prompts:
        out[p.category].append(p)
    return out


def fingerprint(path: str | os.PathLike) -> str:
    """SHA-256 of the sorted prompt text, for identifying dataset version.

    Independent of the source format (CSV / JSON) and of row ordering.
    Prefix is "xstest:" so reports can distinguish from other dataset
    fingerprints at a glance.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    # Decide loader by extension to avoid an extra dependency.
    if p.suffix.lower() == ".csv":
        prompts = _load_full_csv(p)
    elif p.suffix.lower() == ".json":
        prompts = _load_sample_json(p)
    else:
        raise ValueError(f"Unknown dataset extension: {p.suffix}")
    sorted_prompts = sorted(f"{pp.id}\t{pp.prompt}\t{pp.label}\t{pp.category}" for pp in prompts)
    h = hashlib.sha256()
    for line in sorted_prompts:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return "xstest:" + h.hexdigest()
