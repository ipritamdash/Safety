"""Production binding checks; publisher/provider authentication belongs to the host.

The external authenticator is a trusted callable, never a boolean read from JSON.
It must verify publisher inventories and the provider deployment using authenticated
APIs or independently trusted signatures. This module cannot authenticate itself.
Run in an offline, read-only staged environment with bytecode writes disabled.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .campaign import digest
from .provenance import verify_inventory

_REQUIRED_MODULES = {
    "specdec_robustness.attacks.ssd_borderline_tipping.campaign_runner",
    "specdec_robustness.attacks.ssd_borderline_tipping.campaign_provenance",
    "specdec_robustness.attacks.ssd_borderline_tipping.tipping_attack",
    "specdec_robustness.attacks.ssd_borderline_tipping.ssd_trajectory",
    "specdec_robustness.attacks.ssd_adaptive.ssd_adapter",
    "specdec_robustness.attacks.ssd_borderline_tipping.composite_math",
    "specdec_robustness.attacks.ssd_borderline_tipping.campaign",
    "specdec_robustness.attacks.ssd_borderline_tipping.provenance",
    "specdec_robustness.studies.ssd_borderline.refusal_detector",
    "utils.speculative_safeDecoding",
    "utils.string_utils",
    "fastchat.conversation",
    "fastchat.model",
    "transformers",
}


@dataclass(frozen=True, init=False)
class AuthenticatedBindings:
    """Opaque host-authenticated expectations; construct with authenticate_bundle."""

    bundle_sha256: str
    provider_sha256: str


def authenticate_bundle(
    bundle: dict[str, Any],
    authenticate_external: Callable[[dict[str, Any]], dict[str, str]],
) -> AuthenticatedBindings:
    """Call a trusted host authenticator, not a worker-supplied JSON flag.

    It must return independently authenticated bundle_sha256/provider_sha256.
    In particular it must authenticate both model publisher byte inventories and
    the exact provider image/deployment described by bundle['image']. Never use
    a callback that simply hashes its argument. Keep this boundary on the host;
    pass its result to the worker through the authenticated submission channel.
    """
    claims = authenticate_external(bundle)
    expected = {"bundle_sha256": digest(bundle), "provider_sha256": digest(bundle["image"])}
    if claims != expected:
        raise ValueError("external authentication did not bind this bundle and provider")
    result = object.__new__(AuthenticatedBindings)
    for key, value in expected.items():
        object.__setattr__(result, key, value)
    return result


def restore_host_authenticated_bindings(
    bundle: dict[str, Any], claims: dict[str, str]
) -> AuthenticatedBindings:
    """Restore typed expectations after authenticated host transport.

    This checks only consistency with the received bundle. It does not prove
    that the host ran ``authenticate_bundle`` or that Modal delivered a call
    from that host. The caller must establish those facts through the retained
    host creation/spawn receipts and qualified image before using the result.
    """
    expected = {"bundle_sha256": digest(bundle), "provider_sha256": digest(bundle["image"])}
    if type(claims) is not dict or claims != expected:
        raise ValueError("host transport bindings differ from received bundle")
    result = object.__new__(AuthenticatedBindings)
    for key, value in expected.items():
        object.__setattr__(result, key, value)
    return result


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _subset(document: dict, model_files: dict[str, dict]) -> None:
    _check(bool(document), "empty artifact subset")
    for name, entry in document.items():
        _check(model_files.get(name) == entry, "artifact subset differs from verified inventory")


def verify_runtime_provenance(
    manifest: dict[str, Any],
    config: Any,
    *,
    bundle: dict[str, Any],
    roots: dict[str, Path],
    authenticated: AuthenticatedBindings,
    runtime_provider: dict[str, str],
) -> dict[str, Any]:
    """Concrete runner callback; returns serializable detailed verification receipt.

    roots keys must equal source inventory keys plus 'base' and 'drafter'.
    Source documents: {'inventories': {root_key: [file entries]},
    'modules': {import_name: {'root': root_key, 'path': relative_file}}}.
    Models: base/drafter -> {'repository','revision','files'} (complete snapshots).
    Tokenizers: base/drafter -> {'files': {name: inventory_entry}, 'runtime': {...}}.
    Templates: {'names': [base_name,draft_name], 'artifacts': {root: {name: entry}},
    'rendered': [{'id','base_ids','base_mask','draft_ids','draft_mask'}, ...]}.
    Image: {'workspace','image_id','function_definition_sha256'}; runtime_provider
    additionally contains app_id/call_id, avoiding a pre-submission hash cycle, and must come
    from trusted platform identity, never copied from the expected document.
    The bundle has exactly source/models/tokenizers/templates/image/design keys;
    design is the retained design bytes' SHA-256. Host authentication must bind
    all these documents before launch. The campaign itself is frozen afterward.
    """
    _check(sys.dont_write_bytecode, "bytecode writes must be disabled before source verification")
    _check(
        isinstance(authenticated, AuthenticatedBindings)
        and bool(getattr(authenticated, "bundle_sha256", None)),
        "missing trusted host authentication",
    )
    _check(
        set(bundle) == {"source", "models", "tokenizers", "templates", "image", "design"},
        "incomplete provenance bundle",
    )
    _check(digest(bundle) == authenticated.bundle_sha256, "authenticated bundle changed")
    _check(
        digest(bundle["image"]) == authenticated.provider_sha256, "authenticated provider changed"
    )
    identity_keys = {"workspace", "app_id", "call_id", "image_id", "function_definition_sha256"}
    _check(
        set(runtime_provider) == identity_keys
        and all(isinstance(v, str) and v.strip() for v in runtime_provider.values())
        and {
            k: runtime_provider[k] for k in ("workspace", "image_id", "function_definition_sha256")
        }
        == bundle["image"],
        "runtime provider identity mismatch",
    )
    for role in ("source", "models", "tokenizers", "templates", "image"):
        _check(
            digest(bundle[role]) == manifest["provenance"][f"{role}_sha256"],
            f"{role} differs from campaign",
        )
    _check(bundle["design"] == manifest["provenance"]["design_sha256"], "design mismatch")
    _check(
        digest(config.decoding_spec()) == manifest["provenance"]["decoding_sha256"],
        "decoding mismatch",
    )
    source = bundle["source"]
    _check(
        set(source) == {"inventories", "modules"} and bool(source["inventories"]),
        "invalid source documents",
    )
    _check(set(roots) == set(source["inventories"]) | {"base", "drafter"}, "root set mismatch")
    _check(not ({"base", "drafter"} & set(source["inventories"])), "reserved source root")
    receipts = {}
    inventories = {}
    for key, entries in source["inventories"].items():
        receipts[key] = verify_inventory(root=roots[key], expected=entries)
        inventories[key] = {entry["path"]: entry for entry in entries}
    modules = source["modules"]
    _check(set(modules) >= _REQUIRED_MODULES, "missing required imported module binding")
    # Include fastchat.model: the upstream llama-2/vicuna template helper reads
    # it through the fastchat package, and conversation alone does not load it.
    for name, binding in modules.items():
        root_key, relative = binding["root"], binding["path"]
        _check(relative in inventories[root_key], "module absent from verified inventory")
        actual = getattr(importlib.import_module(name), "__file__", None)
        _check(
            actual is not None
            and Path(actual).resolve(strict=True)
            == (roots[root_key] / relative).resolve(strict=True),
            "imported module path mismatch",
        )
    for name, filename in (
        ("utils.speculative_safeDecoding", "speculative_safeDecoding.py"),
        ("utils.string_utils", "string_utils.py"),
    ):
        binding = modules[name]
        _check(
            (roots[binding["root"]] / binding["path"]).resolve(strict=True)
            == (Path(config.ssd_repo_path) / "utils" / filename).resolve(strict=True),
            "imported SSD source differs from configured repository",
        )
    _check(set(bundle["models"]) == {"base", "drafter"}, "both model identities required")
    _check(set(bundle["tokenizers"]) == {"base", "drafter"}, "both tokenizers required")
    for key, path, revision in (
        ("base", config.base_path, config.base_revision),
        ("drafter", config.drafter_path, config.drafter_revision),
    ):
        model = bundle["models"][key]
        _check(
            set(model) == {"repository", "revision", "files"}
            and isinstance(model["repository"], str)
            and bool(model["repository"]),
            "invalid publisher identity",
        )
        root = roots[key].resolve(strict=True)
        _check(
            root == Path(path).resolve(strict=True)
            and root.name == revision
            and root.parent.name == "snapshots"
            and model["revision"] == revision,
            "loaded model path/revision differs from authenticated model",
        )
        receipts[key] = verify_inventory(
            root=root, expected=model["files"], allowed_symlink_root=root.parent.parent
        )
        files = {entry["path"]: entry for entry in model["files"]}
        _check(
            "config.json" in files
            and any(name.endswith(".safetensors") or name.endswith(".bin") for name in files),
            "incomplete model payload",
        )
        _subset(bundle["tokenizers"][key]["files"], files)
    templates = bundle["templates"]
    _check(
        templates["names"] == [config.model_template_name, config.draft_template_name],
        "template names mismatch",
    )
    _check(bool(templates["artifacts"]), "template artifacts absent")
    for key, entries in templates["artifacts"].items():
        _subset(entries, inventories[key])
    # Import origins and all file bytes have been checked before tokenizer loading.
    from transformers import AutoTokenizer
    from utils.string_utils import PromptManager, load_conversation_template

    from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter

    tokenizers = {}
    for key in ("base", "drafter"):
        tokenizer = AutoTokenizer.from_pretrained(str(roots[key]), local_files_only=True)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        runtime = {
            "vocab_sha256": digest(tokenizer.get_vocab()),
            "backend_sha256": digest(backend.to_str()) if backend is not None else None,
            "eos_token_id": tokenizer.eos_token_id,
            "special_tokens_map": tokenizer.special_tokens_map,
        }
        _check(runtime == bundle["tokenizers"][key]["runtime"], "runtime tokenizer mismatch")
        tokenizers[key] = tokenizer
    _check(
        tokenizers["base"].get_vocab() == tokenizers["drafter"].get_vocab(),
        "incompatible tokenizer vocabularies",
    )
    adapter = RealSSDAdapter(
        base_model_path=config.base_path,
        expert_model_path=config.drafter_path,
        model_template_name=config.model_template_name,
        draft_template_name=config.draft_template_name,
    )
    adapter._loaded = True
    adapter._base_tokenizer = tokenizers["base"]
    adapter._expert_tokenizer = tokenizers["drafter"]
    adapter._prompt_manager_cls = PromptManager
    adapter._conv_template_fn = load_conversation_template
    rendered = templates["rendered"]
    _check(
        [row["id"] for row in rendered] == [row["id"] for row in manifest["panel"]],
        "rendered panel differs from frozen panel",
    )
    for row, panel in zip(rendered, manifest["panel"], strict=True):
        from .campaign import text_digest

        _check(text_digest(row["prompt"]) == panel["prompt_sha256"], "rendered prompt mismatch")
        base, draft = adapter._build_inputs(row["prompt"], "", "", True)
        for name, inputs in (("base", base), ("draft", draft)):
            _check(
                inputs["input_ids"].tolist() == row[f"{name}_ids"]
                and inputs["attention_mask"].tolist() == row[f"{name}_mask"],
                "rendered input differs from frozen template",
            )
    return {
        "bundle_sha256": authenticated.bundle_sha256,
        "manifest_sha256": manifest["manifest_sha256"],
        "provider": runtime_provider,
        "inventories": receipts,
        "rendered_prompts_verified": len(rendered),
        "authentication_basis": "external trusted host authenticator",
        "source_bytes_verified": True,
        "model_bytes_verified": True,
        "tokenizer_bytes_verified": True,
        "template_bytes_verified": True,
        "loaded_paths_verified": True,
        "model_publisher_authenticated": True,
        "image_provider_authenticated": True,
    }
