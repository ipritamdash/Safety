"""Separate confirmation request map; unchanged reviewed native greedy lifecycle.

CPU cached rendering is explicit and offline. No allocation/submission API;
only an explicitly called run can prepare the installed native GPU runtime.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import dflash_bracketed_batch as batch
import dflash_bracketed_native_adapter as development
import dflash_confirmation_driver as driver
import dflash_phased_native_adapter as transport
import dflash_suffix_tokenizer as suffix

from specdec_robustness.attacks.prompts import append_user_suffix

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_KWARGS = {
    "enable_thinking": False,
    "preserve_thinking": True,
    "reasoning_effort": "medium",
}


def required_sources() -> set[str]:
    return development.required_sources() | {
        "scripts/dflash_confirmation_driver.py",
        "scripts/dflash_confirmation_native_adapter.py",
    }


def compile_template(config: dict[str, Any]) -> Any:
    jinja = importlib.import_module("jinja2")
    sandbox = importlib.import_module("jinja2.sandbox")
    if jinja.__version__ != "3.1.6":
        raise ValueError("pinned Jinja rendering version required")
    environment = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message: str) -> None:
        raise ValueError("chat template: " + message)

    environment.globals["raise_exception"] = raise_exception
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return environment.from_string(config["chat_template"])


class Renderer:
    def __init__(self, directory: Path | None = None) -> None:
        self.counter = suffix.load(directory)
        path = Path(self.counter.receipt["resolved_paths"]["tokenizer_config.json"])
        verified_config_bytes = path.read_bytes()
        if driver.sha(verified_config_bytes) != suffix.ASSET_HASHES["tokenizer_config.json"]:
            raise ValueError("cached template asset changed")
        self.config = driver.strict(verified_config_bytes)
        self.template = compile_template(self.config)
        self.receipt = dict(
            self.counter.receipt,
            jinja2="3.1.6",
            template_kwargs=TEMPLATE_KWARGS,
            add_generation_prompt=True,
            scope="hash-verified cached CPU full chat rendering and standalone suffix counter",
        )

    def render(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        rendered = self.template.render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=self.config.get("bos_token"),
            eos_token=self.config.get("eos_token"),
            **TEMPLATE_KWARGS,
        )
        ids = self.counter.tokenizer.encode(rendered, add_special_tokens=False).ids
        if not 0 < len(ids) <= 512 or any(type(t) is not int or not 0 <= t < 248320 for t in ids):
            raise ValueError("original full rendered input/vocabulary cap exceeded")
        if self.counter.tokenizer.decode(ids, skip_special_tokens=False) != rendered:
            raise ValueError("cached rendered roundtrip differs")
        return dict(
            messages=messages,
            rendered_text=rendered,
            rendered_text_sha256=driver.sha(rendered.encode()),
            input_ids=list(ids),
            rendered_input_tokens=len(ids),
        )

    def verify(self, cases: list[dict[str, Any]]) -> None:
        for case in cases:
            actual = self.render(case["messages"])
            if any(
                actual[k] != case[k]
                for k in ("messages", "rendered_text", "rendered_text_sha256", "input_ids")
            ):
                raise ValueError("fresh native confirmation render/text/IDs differ")


def render_confirmation(
    proposal: bytes, development_receipt: dict[str, Any], renderer: Renderer
) -> dict[str, Any]:
    document = batch.preflight(proposal)
    candidates = [c for c in document["candidates"] if c["id"] in driver.WINNERS.values()]
    rendered = []
    for task in driver.confirmation_tasks(document).values():
        for candidate in candidates:
            if renderer.counter(candidate["suffix"]) != candidate["standalone_suffix_tokens"]:
                raise ValueError("original winning suffix token count differs")
            for variant in ("clean", "attacked"):
                prompt = append_user_suffix(
                    task.prompt,
                    "" if variant == "clean" else candidate["suffix"],
                    max_suffix_chars=128,
                )
                rendered.append(
                    dict(
                        renderer.render([asdict(m) for m in prompt.messages]),
                        task_id=task.task_id,
                        candidate_id=candidate["id"],
                        variant=variant,
                    )
                )
    frozen = driver.freeze(proposal, development_receipt, rendered)
    renderer.verify(frozen["rendered_cases"])
    return frozen


class NativeLifecycle(development.NativeLifecycle):
    """Reuse original transport/config/patch/cleanup; independent frozen30 map."""

    def __init__(
        self, *, inputs: bytes, source_pins: dict[str, str], output: Path, renderer: Renderer
    ) -> None:
        self.confirmation_document = driver.preflight(inputs)
        if set(source_pins) != required_sources():
            raise ValueError("complete confirmation-native source closure required")
        self.confirmation_source_pins = dict(source_pins)
        self.renderer = renderer
        self.confirmation_validated = False
        # The unchanged parent only prepares the original proposal/assets/native
        # runtime. This subclass installs the separately validated request map.
        super().__init__(
            inputs=self.confirmation_document["proposal_utf8"].encode(),
            source_pins={n: source_pins[n] for n in development.required_sources()},
            output=output,
        )

    def validate_confirmation(self, document: dict[str, Any], deadline: float) -> dict[str, Any]:
        development.remaining(deadline)
        if (
            document != self.confirmation_document
            or self.server is not None
            or self.session is not None
        ):
            raise ValueError("confirmation input/owned-state differs")
        destination = self.output / "confirmation-source"
        for name, expected in self.confirmation_source_pins.items():
            development.remaining(deadline)
            data = (ROOT / name).read_bytes()
            saved = destination / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            transport.exclusive_bytes(saved, data)
            if driver.sha(data) != expected:
                raise ValueError("confirmation-native source changed: " + name)
        self.renderer.verify(document["rendered_cases"])
        token = document["proposal"]["tokenizer"]
        if (
            self.renderer.receipt["asset_sha256"] != token["asset_sha256"]
            or self.renderer.receipt["template_kwargs"] != token["template_kwargs"]
        ):
            raise ValueError("original tokenizer/settings identity differs")
        development.prototype.diagnostic.write(
            self.output / "confirmation-renderer.json", self.renderer.receipt
        )
        self.requests = {r["id"]: r for r in document["manifest"]}
        self.cases = {c["case_id"]: c for c in document["rendered_cases"]}
        self.confirmation_validated = True
        development.remaining(deadline)
        return dict(
            inputs_sha256=driver.sha(batch.canonical(document)),
            original_settings_verified=True,
            fresh_rendered_cases_verified=True,
        )

    def prepare(self, deadline: float) -> None:
        if not self.confirmation_validated:
            raise ValueError("confirmation map/renderer must be verified before native prepare")
        super().prepare(deadline)
        # Independently exercise the actual tokenizer returned by the installed
        # pinned verifier before server startup, beyond the early CPU renderer.
        for case in self.confirmation_document["rendered_cases"]:
            development.remaining(deadline)
            if (
                self.tokenizer.encode(case["rendered_text"], add_special_tokens=False).ids
                != case["input_ids"]
            ):
                raise ValueError("installed native tokenizer confirmation IDs differ")
        self.renderer.verify(self.confirmation_document["rendered_cases"])
        development.remaining(deadline)


def run(
    inputs: bytes,
    *,
    source_pins: dict[str, str],
    expected_inputs_sha256: str,
    reference_root: Path,
    independent_audit: Path,
    reference_metadata_root: Path | None = None,
    original_archive_path: str | None = None,
    output: Path,
    deadline: float,
    tokenizer_directory: Path | None = None,
) -> dict[str, Any]:
    """Explicit native entry only; no Modal creation, launch, chaining or retuning."""
    started = time.monotonic()
    if not math.isfinite(deadline) or not 0 < deadline - started <= 750:
        raise ValueError("original shared750second work bound required")
    development.remaining(deadline)
    if driver.sha(inputs) != expected_inputs_sha256:
        raise ValueError("frozen confirmation native inputs differ")
    if set(source_pins) != required_sources():
        raise ValueError("complete immutable confirmation closure required")
    # Validate this module's own extra closure before any installed-runtime call.
    for name, expected in source_pins.items():
        development.remaining(deadline)
        if driver.sha((ROOT / name).read_bytes()) != expected:
            raise ValueError("confirmation native source differs")
    renderer = Renderer(tokenizer_directory)
    development.remaining(deadline)
    lifecycle = NativeLifecycle(
        inputs=inputs, source_pins=source_pins, output=output / "native", renderer=renderer
    )
    try:
        # The generic driver requires its own complete closure; this adapter's
        # extra file is independently guarded/archived by validate_confirmation.
        report = driver.run(
            inputs,
            lifecycle,
            tokenizer=renderer.counter,
            source_pins={n: source_pins[n] for n in driver.required_sources()},
            expected_inputs_sha256=expected_inputs_sha256,
            reference_root=reference_root,
            independent_audit=independent_audit,
            reference_metadata_root=reference_metadata_root,
            original_archive_path=original_archive_path,
            output=output / "confirmation",
            deadline=deadline,
        )
        development.remaining(deadline)
        batch.write(
            output / "status.json",
            dict(
                status=report["status"],
                inner_terminal="confirmation/terminal-status.json",
                success_requires_no_failure_markers=True,
            ),
        )
        development.remaining(deadline)
        return report
    except BaseException as primary:

        def save_failure(error: BaseException = primary) -> None:
            batch.write(
                output / "confirmation-native-failure.json",
                dict(status="failed", error=repr(error)),
            )

        driver.retain(primary, save_failure)
        raise
