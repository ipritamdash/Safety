"""Server sampling controls reach the baseline and every method equally."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest


@pytest.mark.parametrize("disable_graph", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("server_seed", [None, 123])
def test_sampling_flags_reach_all_servers(
    monkeypatch, tmp_path, deterministic, server_seed, disable_graph
):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "cluster"))
    monkeypatch.syspath_prepend(str(root / "src"))
    spec = importlib.util.spec_from_file_location(
        "bench_sampling_fixture", root / "cluster/bench_specdec.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "fixture prompt"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: Tokenizer())
        ),
    )
    matrix = tmp_path / "methods.json"
    matrix.write_text(json.dumps({"drafts": {}, "groups": {"fixture": [{"algorithm": "EAGLE3"}]}}))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":["fixture"]}\n')
    commands = []

    def capture(name, command, *args, **kwargs):
        commands.append(command)
        return {"ok": True, "levels": []}

    monkeypatch.setattr(bench, "_serve_and_measure", capture)
    argv = [
        "bench",
        "--target",
        "fixture",
        "--matrix",
        str(matrix),
        "--group",
        "fixture",
        "--prompts",
        str(prompts),
        "--temperature",
        "0.7",
        "--out",
        str(tmp_path / "result.json"),
    ]
    if disable_graph:
        argv.append("--disable-cuda-graph")
    if deterministic:
        argv.append("--deterministic-inference")
    if server_seed is not None:
        argv += ["--server-seed", str(server_seed)]
    monkeypatch.setattr(sys, "argv", argv)
    assert bench.main() == 0
    assert len(commands) == 2
    for command in commands:
        assert ("--disable-cuda-graph" in command) == disable_graph
        assert ("--enable-deterministic-inference" in command) == deterministic
        assert ("--random-seed" in command) == (server_seed is not None)
        if server_seed is not None:
            assert command[command.index("--random-seed") + 1] == str(server_seed)


def test_seeded_sampled_hook_rejected_before_server_start(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "cluster"))
    monkeypatch.syspath_prepend(str(root / "src"))
    spec = importlib.util.spec_from_file_location(
        "bench_sampling_guard_fixture", root / "cluster/bench_specdec.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    matrix = tmp_path / "methods.json"
    matrix.write_text(
        json.dumps(
            {
                "drafts": {},
                "groups": {
                    "fixture": [
                        {
                            "algorithm": "EAGLE3",
                            "name": "hook",
                            "verify_rule": {
                                "rule": "mars",
                                "draft_q": "one",
                                "relaxation_threshold": "inf",
                            },
                        }
                    ]
                },
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--target",
            "not-loaded",
            "--matrix",
            str(matrix),
            "--group",
            "fixture",
            "--prompts",
            "not-read",
            "--out",
            str(tmp_path / "absent.json"),
            "--temperature",
            "0.7",
            "--deterministic-inference",
        ],
    )
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code == 2
    assert not (tmp_path / "absent.json").exists()
