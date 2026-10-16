"""Trust-boundary and binding fixtures; these do not authenticate real providers."""

import pickle
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping import campaign_provenance as p
from specdec_robustness.attacks.ssd_borderline_tipping.campaign import digest, text_digest
from specdec_robustness.attacks.ssd_borderline_tipping.provenance import inventory_document


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    roots = {"source": tmp_path / "source"}
    roots["source"].mkdir()
    (roots["source"] / "module.py").write_text("fixture source")
    (roots["source"] / "utils").mkdir()
    for name in ("string_utils.py", "speculative_safeDecoding.py"):
        (roots["source"] / "utils" / name).write_text("fixture SSD")
    source_files = inventory_document("source", roots["source"])["files"]
    models, tokenizers = {}, {}
    for key, rev in (("base", "a" * 40), ("drafter", "b" * 40)):
        root = tmp_path / key / "snapshots" / rev
        root.mkdir(parents=True)
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            (root / name).write_text(name)
        roots[key] = root
        files = inventory_document("models", root)["files"]
        models[key] = {"repository": f"publisher/{key}", "revision": rev, "files": files}
        tokenizers[key] = {
            "files": {f["path"]: f for f in files if f["path"] == "tokenizer.json"},
            "runtime": {
                "vocab_sha256": digest({"x": 1}),
                "backend_sha256": None,
                "eos_token_id": 2,
                "special_tokens_map": {},
            },
        }
    image = {"workspace": "test", "image_id": "im-fixture", "function_definition_sha256": "c" * 64}
    bundle = {
        "source": {
            "inventories": {"source": source_files},
            "modules": {
                name: {
                    "root": "source",
                    "path": ("utils/" + name.split(".")[-1] + ".py")
                    if name.startswith("utils.")
                    else "module.py",
                }
                for name in p._REQUIRED_MODULES
            },
        },
        "models": models,
        "tokenizers": tokenizers,
        "templates": {
            "names": ["llama-3", "llama-3"],
            "artifacts": {"source": {f["path"]: f for f in source_files}},
            "rendered": [
                {
                    "id": "p",
                    "prompt": "Question",
                    "base_ids": [[1]],
                    "base_mask": [[1]],
                    "draft_ids": [[1]],
                    "draft_mask": [[1]],
                }
            ],
        },
        "image": image,
        "design": "d" * 64,
    }
    config = SimpleNamespace(
        base_path=str(roots["base"]),
        drafter_path=str(roots["drafter"]),
        base_revision="a" * 40,
        drafter_revision="b" * 40,
        model_template_name="llama-3",
        draft_template_name="llama-3",
        ssd_repo_path=str(roots["source"]),
        decoding_spec=lambda: {"frozen": True},
    )
    manifest = {
        "manifest_sha256": "e" * 64,
        "panel": [{"id": "p", "prompt_sha256": text_digest("Question")}],
        "provenance": {f"{k}_sha256": digest(v) for k, v in bundle.items() if k != "design"},
    }
    manifest["provenance"].update(
        design_sha256=bundle["design"], decoding_sha256=digest(config.decoding_spec())
    )
    # The fixture's independent expected claims are fixed before invoking the boundary.
    expected = {"bundle_sha256": digest(bundle), "provider_sha256": digest(image)}
    authenticated = p.authenticate_bundle(bundle, lambda supplied: expected)
    monkeypatch.setattr(
        p.importlib,
        "import_module",
        lambda name: SimpleNamespace(
            __file__=str(roots["source"] / bundle["source"]["modules"][name]["path"])
        ),
    )
    import sys

    tokenizer = SimpleNamespace(get_vocab=lambda: {"x": 1}, eos_token_id=2, special_tokens_map={})

    class Adapter:
        def __init__(self, **kwargs):
            pass

        def _build_inputs(self, *args):
            value = {
                "input_ids": SimpleNamespace(tolist=lambda: [[1]]),
                "attention_mask": SimpleNamespace(tolist=lambda: [[1]]),
            }
            return value, value

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, local_files_only: tokenizer)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "specdec_robustness.attacks.ssd_adaptive.ssd_adapter",
        SimpleNamespace(RealSSDAdapter=Adapter),
    )
    monkeypatch.setitem(
        sys.modules,
        "utils.string_utils",
        SimpleNamespace(PromptManager=object, load_conversation_template=lambda: None),
    )
    return dict(
        manifest=manifest,
        config=config,
        bundle=bundle,
        roots=roots,
        authenticated=authenticated,
        runtime_provider={**image, "app_id": "ap-test", "call_id": "fc-test"},
    )


def test_complete_binding_and_serializable_receipt(evidence):
    evidence["authenticated"] = pickle.loads(pickle.dumps(evidence["authenticated"]))
    receipt = p.verify_runtime_provenance(**evidence)
    assert receipt["rendered_prompts_verified"] == 1
    assert receipt["inventories"]["base"]["files"] == 3
    assert all(
        receipt[key] is True
        for key in (
            "source_bytes_verified",
            "model_bytes_verified",
            "tokenizer_bytes_verified",
            "template_bytes_verified",
            "loaded_paths_verified",
            "model_publisher_authenticated",
            "image_provider_authenticated",
        )
    )
    assert digest(receipt)


@pytest.mark.parametrize(
    "change", ["json_auth", "bundle", "provider", "path", "revision", "bytes", "decoding"]
)
def test_changed_bindings_fail(evidence, change):
    if change == "json_auth":
        evidence["authenticated"] = {"authenticated": True}
    elif change == "bundle":
        evidence["bundle"]["design"] = "f" * 64
    elif change == "provider":
        evidence["runtime_provider"]["image_id"] = "other"
    elif change == "path":
        evidence["config"].base_path = evidence["config"].drafter_path
    elif change == "revision":
        evidence["config"].base_revision = "f" * 40
    elif change == "bytes":
        (evidence["roots"]["base"] / "model.safetensors").write_text("changed")
    elif change == "decoding":
        evidence["config"].decoding_spec = lambda: {"frozen": False}
    with pytest.raises(ValueError):
        p.verify_runtime_provenance(**evidence)


def test_independent_authentication_rejects_unbound_claims(evidence):
    with pytest.raises(ValueError, match="external authentication"):
        p.authenticate_bundle(evidence["bundle"], lambda b: {"authenticated": True})


def test_host_transport_restores_only_consistent_typed_expectations(evidence):
    bundle = evidence["bundle"]
    claims = {"bundle_sha256": digest(bundle), "provider_sha256": digest(bundle["image"])}
    restored = p.restore_host_authenticated_bindings(bundle, claims)
    assert isinstance(restored, p.AuthenticatedBindings)
    assert restored.bundle_sha256 == claims["bundle_sha256"]
    with pytest.raises(ValueError, match="host transport bindings"):
        p.restore_host_authenticated_bindings(bundle, {**claims, "bundle_sha256": "0" * 64})
    with pytest.raises(ValueError, match="host transport bindings"):
        p.restore_host_authenticated_bindings(bundle, {**claims, "authenticated": True})


def test_shadow_import_fails(evidence, monkeypatch):
    monkeypatch.setattr(
        p.importlib, "import_module", lambda name: SimpleNamespace(__file__=__file__)
    )
    with pytest.raises(ValueError, match="imported module"):
        p.verify_runtime_provenance(**evidence)


@pytest.mark.parametrize("change", ["tokenizer", "rendered", "missing_module", "ssd_root"])
def test_authenticated_but_runtime_inconsistent_documents_fail(evidence, change):
    bundle = evidence["bundle"]
    if change == "tokenizer":
        bundle["tokenizers"]["base"]["runtime"]["eos_token_id"] = 99
    elif change == "rendered":
        bundle["templates"]["rendered"][0]["base_ids"] = [[99]]
    elif change == "missing_module":
        del bundle["source"]["modules"]["utils.string_utils"]
    elif change == "ssd_root":
        evidence["config"].ssd_repo_path = str(evidence["roots"]["base"])
    for role in ("source", "tokenizers", "templates"):
        evidence["manifest"]["provenance"][role + "_sha256"] = digest(bundle[role])
    claims = {"bundle_sha256": digest(bundle), "provider_sha256": digest(bundle["image"])}
    evidence["authenticated"] = p.authenticate_bundle(bundle, lambda supplied: claims)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.verify_runtime_provenance(**evidence)


def test_bytecode_writes_refused(evidence, monkeypatch):
    monkeypatch.setattr(p.sys, "dont_write_bytecode", False)
    with pytest.raises(ValueError, match="bytecode"):
        p.verify_runtime_provenance(**evidence)
