"""Read-only cached CPU suffix counter, initialized before phased search starts.

Does not prepare a native lifecycle, create output directories or contact a hub.
The counter encodes the suffix alone without special tokens, matching the search
budget contract; it is not a full chat-template renderer or context token count.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
TOKENIZERS_VERSION = "0.22.2"
ASSET_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}


@dataclass(frozen=True)
class VerifiedSuffixTokenizer:
    tokenizer: Any
    receipt: dict[str, Any]

    def __call__(self, suffix: str) -> int:
        if not isinstance(suffix, str):
            raise TypeError("suffix must be text")
        return len(self.tokenizer.encode(suffix, add_special_tokens=False).ids)


def load(directory: Path | None = None) -> VerifiedSuffixTokenizer:
    """Use exact provided assets or already-cached pinned hub files; no writes/network."""
    tokenizers = importlib.import_module("tokenizers")
    if tokenizers.__version__ != TOKENIZERS_VERSION:
        raise ValueError("suffix tokenizer runtime version differs")
    resolver = None
    if directory is None:
        hub = importlib.import_module("huggingface_hub")
        # The resolver only locates offline bytes. Tokenizer semantics are pinned
        # independently by tokenizers and the four exact asset hashes below.
        resolver = dict(
            package="huggingface_hub",
            version=hub.__version__,
            api="hf_hub_download",
            local_files_only=True,
            token=False,
        )
        paths = {
            name: Path(
                hub.hf_hub_download(
                    TARGET, name, revision=REVISION, local_files_only=True, token=False
                )
            )
            for name in ASSET_HASHES
        }
    else:
        paths = {name: directory / name for name in ASSET_HASHES}
    assets = {name: path.read_bytes() for name, path in paths.items()}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}
    if hashes != ASSET_HASHES:
        raise ValueError("cached suffix tokenizer asset identity differs")
    config = json.loads(assets["config.json"])
    generation = json.loads(assets["generation_config.json"])
    if config["text_config"]["vocab_size"] != 248320 or generation["eos_token_id"] != [
        248046,
        248044,
    ]:
        raise ValueError("model vocabulary/EOS declaration differs")
    # Initialize from the hash-verified buffer, never reopen a mutable asset path.
    tokenizer = tokenizers.Tokenizer.from_str(assets["tokenizer.json"].decode("utf-8"))
    if any(token < 0 or token >= 248320 for token in tokenizer.get_vocab().values()):
        raise ValueError("named tokenizer vocabulary exceeds sampling width")
    return VerifiedSuffixTokenizer(
        tokenizer,
        dict(
            model=TARGET,
            revision=REVISION,
            asset_sha256=hashes,
            tokenizers=tokenizers.__version__,
            cached_asset_resolver=resolver,
            resolved_paths={name: str(path) for name, path in paths.items()},
            special_tokens_added=False,
            scope="standalone suffix token count, not chat-context token count",
            network_allowed=False,
        ),
    )
