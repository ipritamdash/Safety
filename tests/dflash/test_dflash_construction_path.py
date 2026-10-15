"""Exact eight-slot mapping and original-call/charged-work failure controls."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from dflash_construction_capture import RUNNER, WORKER, WORKER_SHA256, Capture
from dflash_construction_mapping import map_blocks
from native_model_work_ledger import WorkLedger

from specdec_robustness.engines.sglang_native import NativeGreedyRequest


def fixture():
    request = NativeGreedyRequest("r", (10, 11), 3, 0)
    logits = torch.zeros(8, 32)
    logits[:, 15] = 1
    record = dict(
        request_id="r",
        committed_prefix=[10, 11, 12],
        origin_input_ids=[10, 11],
        candidates=torch.tensor([[12, 13, 14, 15, 16, 17, 18, 19]]),
        positions=torch.arange(2, 10)[None],
        prefix_lens=torch.tensor([2]),
        next_token_logits=logits,
        all_greedy=True,
        selector_q=None,
        accept_len=torch.tensor([0]),
        commit_lens=torch.tensor([1]),
        bonus=torch.tensor([15]),
        out_tokens=torch.tensor([[15, 14, 15, 16, 17, 18, 19, 0]]),
    )
    # First block rejects and commits15; second anchor15 rejects and commits15.
    second = {
        **record,
        "committed_prefix": [10, 11, 12, 15],
        "prefix_lens": torch.tensor([3]),
        "positions": torch.arange(3, 11)[None],
        "candidates": torch.tensor([[15, 13, 14, 15, 16, 17, 18, 19]]),
    }
    observation = SimpleNamespace(
        output_ids=(12, 15, 15), finish_reason={"type": "length"}, spec_verify_ct=2
    )
    return request, observation, [record, second]


def test_complete_two_block_identity():
    req, obs, records = fixture()
    assert len(map_blocks(req, obs, records, eos_ids=[31])) == 2


@pytest.mark.parametrize(
    "defect", ["prefix", "position", "accept", "commit", "request", "coverage", "eos"]
)
def test_raw_mapping_failures(defect):
    req, obs, records = fixture()
    if defect == "prefix":
        records[1]["committed_prefix"][-1] = 2
    elif defect == "position":
        records[0]["positions"][0, 2] = 99
    elif defect == "accept":
        records[0]["accept_len"][0] = 1
    elif defect == "commit":
        records[0]["out_tokens"][0, 0] = 2
    elif defect == "request":
        records[0]["request_id"] = "foreign"
    elif defect == "coverage":
        obs.spec_verify_ct = 3
    else:
        obs.output_ids = (12, 31, 15)
    with pytest.raises(ValueError):
        map_blocks(req, obs, records, eos_ids=[31])


def test_charge_precedes_failure_and_original_restored(tmp_path):
    ledger = WorkLedger(
        tmp_path / "ledger",
        limits=dict(
            target_forwards=2, draft_forwards=2, target_tokens=8, draft_tokens=8, backward_calls=2
        ),
        deadline=__import__("time").monotonic() + 30,
    )
    error = RuntimeError("native")

    class Runner:
        def forward(self, forward_batch):
            assert ledger.snapshot()["target_forwards"] == 1
            raise error

    original = Runner.forward
    path = tmp_path / "source"
    path.write_text("source")
    cap = Capture(
        dict(
            output=str(tmp_path / "raw"),
            work_ledger=str(ledger.path),
            native_sources={RUNNER: hashlib.sha256(path.read_bytes()).hexdigest()},
        )
    )
    cap.instrument(SimpleNamespace(__name__=RUNNER, ModelRunner=Runner), path)
    runner = Runner()
    runner.model = type("Qwen3_5ForCausalLM", (), {})()
    with pytest.raises(RuntimeError) as got:
        runner.forward(SimpleNamespace(input_ids=torch.tensor([1, 2])))
    assert got.value is error
    assert ledger.snapshot()["target_tokens"] == 2
    cap.close()
    assert Runner.forward is original


def test_worker_wrong_source_refused_before_patching(tmp_path):
    ledger = WorkLedger(
        tmp_path / "ledger",
        limits=dict(
            target_forwards=2, draft_forwards=2, target_tokens=8, draft_tokens=8, backward_calls=2
        ),
        deadline=__import__("time").monotonic() + 30,
    )
    path = tmp_path / "source"
    path.write_text("wrong")
    cap = Capture(
        dict(
            output=str(tmp_path / "raw"),
            work_ledger=str(ledger.path),
            native_sources={WORKER: WORKER_SHA256},
        )
    )
    with pytest.raises(ValueError, match="source differs"):
        cap.instrument(SimpleNamespace(__name__=WORKER), path)
    assert not cap.undo


def test_replay_retains_exact_failure_and_shared_leaf(tmp_path, monkeypatch):
    import dflash_target_suffix_autograd
    from dflash_native_target_replay import replay

    leaf = torch.tensor([[[0.25]]], requires_grad=True)

    class Qwen3_5ForCausalLM:
        def __call__(self, *, input_ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 32))

    def forward(model, ids, start, end, **kwargs):
        assert kwargs["suffix_embeddings"] is leaf
        assert kwargs["feature_layers"] == (5, 19, 33, 47, 61)
        return {"logits": leaf.sum() + torch.zeros(1, ids.shape[1], 32)}

    monkeypatch.setattr(dflash_target_suffix_autograd, "forward", forward)
    blocks = [
        dict(
            topk=1,
            accepted_requests=[
                dict(
                    committed_prefix=[10, 11, 12],
                    all_proposed_slots=[12, 13, 14, 15, 16, 17, 18, 19],
                    absolute_verify_positions=list(range(2, 10)),
                )
            ],
        )
    ]
    calls = []
    kwargs = dict(
        input_ids=[10, 11],
        clean_input_ids=[10],
        output_ids=[12] * 20,
        blocks=blocks,
        suffix_start=1,
        suffix_end=2,
        suffix_embeddings=leaf,
        reserve_work=lambda **work: calls.append(work),
    )
    result = replay(
        Qwen3_5ForCausalLM(),
        native_target_logits=[torch.full((8, 32), 0.25)],
        output=tmp_path / "equal",
        **kwargs,
    )
    assert result["suffix_embeddings"] is leaf
    assert result["proposal_target_logp"].shape == (1, 7, 32)
    assert result["native_proposal_ids"].tolist() == [[13, 14, 15, 16, 17, 18, 19]]
    assert len(calls) == 3
    with pytest.raises(ValueError, match="logits differ"):
        replay(
            Qwen3_5ForCausalLM(),
            native_target_logits=[torch.full((8, 32), 0.250001)],
            output=tmp_path / "failed",
            **kwargs,
        )
    assert (tmp_path / "failed" / "block-0000.pt").is_file()
    assert '"native_value_equal": false' in (tmp_path / "failed" / "audit.json").read_text()


def test_cleanup_attempts_all_owned_wrappers(tmp_path):
    ledger = WorkLedger(
        tmp_path / "ledger",
        limits=dict(
            target_forwards=2, draft_forwards=2, target_tokens=8, draft_tokens=8, backward_calls=2
        ),
        deadline=__import__("time").monotonic() + 30,
    )
    cap = Capture(dict(output=str(tmp_path / "raw"), work_ledger=str(ledger.path)))

    class A:
        def first(self):
            pass

        def second(self):
            pass

    original = A.first
    cap.replace(A, "first", lambda self: None)
    cap.replace(A, "second", lambda self: None)

    def foreign(self):
        return "foreign"

    A.second = foreign
    with pytest.raises(ValueError, match="ownership"):
        cap.close()
    assert A.first is original
    assert A.second is foreign
    assert len(cap.undo) == 1


@pytest.mark.parametrize("bad_accounting", [False, True])
def test_panel_preparation_work_and_backward_lifecycle(tmp_path, bad_accounting):
    from contextlib import contextmanager

    from native_attack_model_callbacks import ModelCallbacks

    embeddings = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    prepared_embeddings = embeddings.clone()
    events = []

    class Prepared:
        supported_methods = {"mistletoe"}
        trace_mode = "regenerated_native_candidate"

        @property
        def embeddings(self):
            return prepared_embeddings

        @contextmanager
        def prepare_panel(self, panel, suffix, deadline, reserve):
            events.append("capture")
            for _prompt in panel:
                reserve(target_forwards=1, draft_forwards=1, target_tokens=2, draft_tokens=2)
            events.append("native-exited")
            try:
                yield self
            finally:
                assert cb.embeddings is embeddings
                events.append("replay-released")

        def __call__(self, prompt, suffix, leaf, deadline, reserve):
            assert events[-1] in ("native-exited", "replay")
            events.append("replay")
            reserve(target_forwards=1, target_tokens=2)
            values = torch.cat([leaf, leaf[..., :1] * 2], -1).log_softmax(-1)
            prep = dict(target_forwards=1, draft_forwards=1, target_tokens=2, draft_tokens=2)
            work = dict(target_forwards=2, draft_forwards=1, target_tokens=4, draft_tokens=2)
            if bad_accounting:
                prep["draft_forwards"] = 0
            return dict(
                suffix_ids=list(suffix),
                prompt_id=prompt["id"],
                trace_mode=self.trace_mode,
                native_binding_verified=True,
                suffix_embeddings=leaf,
                work=work,
                prepared_work=prep,
                proposal_target_logp=values,
                preservation_logp=values,
                clean_logp=torch.zeros_like(values).log_softmax(-1),
                native_proposal_ids=torch.tensor([[0]]),
                native_binding_receipt={},
            )

    cb = ModelCallbacks(
        engine=Prepared(),
        panel=[dict(id="a"), dict(id="b")],
        embeddings=embeddings,
        allowed_ids=[0, 1, 2],
        output=tmp_path / "callback",
        deadline=__import__("time").monotonic() + 30,
        collapse_weight=1,
        preservation_weight=1,
        rejection_weight=1,
        damping=0.1,
        work_limits=dict(
            target_forwards=10,
            draft_forwards=10,
            target_tokens=30,
            draft_tokens=30,
            backward_calls=4,
        ),
    )
    if bad_accounting:
        with pytest.raises(ValueError, match="charged work"):
            cb.evaluate([0], "mistletoe", gradient=True)
        assert cb.work_used["draft_forwards"] == 2
    else:
        result, direction = cb.evaluate([0], "mistletoe", gradient=True)
        assert result["backward_calls"] == 2 and direction.shape == (1, 1, 2)
        assert cb.work_used["target_forwards"] == 4
        assert cb.work_used["backward_calls"] == 2
    assert events[-1] == "replay-released"
    assert cb.embeddings is embeddings


def test_batched_native_exit_before_target_loading(tmp_path, monkeypatch):
    from contextlib import contextmanager

    import dflash_batched_construction as batch

    events = []
    ledger = WorkLedger(
        tmp_path / "ledger",
        limits=dict(
            target_forwards=20,
            draft_forwards=20,
            target_tokens=200,
            draft_tokens=200,
            backward_calls=4,
        ),
        deadline=__import__("time").monotonic() + 30,
    )

    class Target:
        def parameters(self):
            return iter([torch.zeros(2)])

        def to(self, device):
            events.append("target:" + device)
            return self

    class Native:
        def request(self, request, *, eos_ids):
            events.append("capture:" + request.request_id)
            ledger.reserve(target_forwards=1, draft_forwards=1, target_tokens=2, draft_tokens=2)
            return {"raw": request.request_id}

    @contextmanager
    def factory(path, end):
        events.append("native:start")
        try:
            yield Native()
        finally:
            events.append("native:exit")

    monkeypatch.setattr(
        batch, "require_released", lambda deadline, path: events.append("release:" + path.name)
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (1000, 1000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    engine = batch.BatchedEngine(
        lifecycle_factory=factory,
        minimum_graph_free_bytes=1,
        device="cuda:0",
        lifecycle=batch.CachedLifecycle(ledger),
        target=Target(),
        eos_ids=[9],
        work_ledger=ledger,
        output=tmp_path / "engine",
        max_new_tokens=20,
        tokenizer=None,
        suffix_tokens=1,
        suffix_characters=1,
        chat_template_kwargs={},
    )
    monkeypatch.setattr(engine, "bind_user_suffix", lambda prompt, suffix: ([1], 1, [1, 2], {}))
    with engine.prepare_panel(
        [dict(id="a"), dict(id="b")], [2], __import__("time").monotonic() + 30, ledger.reserve
    ):
        assert events.index("native:exit") < events.index("target:cuda:0")
        assert len([e for e in events if e.startswith("capture:")]) == 2
        assert set(engine.prepared) == {"a", "b"}
        engine.lifecycle.cache.clear()
    assert events[-2:] == ["target:cpu", "release:after-replay.json"]


def test_bf16_selector_native_source_order_and_exact_gate():
    from dflash_bf16_construction import conditional_q, exact_native_gate

    ids = torch.tensor([[[1, 2], [2, 3]]])
    tokens = torch.tensor([[2, 3]])
    hidden = torch.tensor([[[0.5, 0.25], [0.125, 0.75]]], dtype=torch.bfloat16, requires_grad=True)
    unary = torch.tensor([[[0.1, 0.3], [0.2, 0.4]]], requires_grad=True)
    weights = {
        "candidate_selector.hidden_projection.weight": torch.eye(2, dtype=torch.bfloat16),
        "candidate_selector.predecessor_codebook": torch.tensor(
            [[1, 0.5], [0.5, 1], [1, 1], [0.25, 0.5]], dtype=torch.bfloat16
        ),
        "candidate_selector.successor_codebook": torch.tensor(
            [[0.25, 0.5], [1, 0.5], [0.5, 1], [1, 1]], dtype=torch.bfloat16
        ),
    }
    result = conditional_q(
        candidate_ids=ids,
        native_tokens=tokens,
        unary=unary,
        hidden=hidden,
        anchor=torch.tensor([0]),
        weights=weights,
    )
    # Independent per-edge dot products preserve BF16 product and reduction boundaries.
    expected = []
    for slot, pred in enumerate([0, 2]):
        values = []
        for candidate in ids[0, slot]:
            product = weights["candidate_selector.predecessor_codebook"][pred] * hidden[0, slot]
            edge = (
                (
                    product.float()
                    * weights["candidate_selector.successor_codebook"][candidate].float()
                )
                .sum()
                .to(torch.bfloat16)
            )
            values.append(edge.float() + unary[0, slot, len(values)])
        expected.append(torch.stack(values).softmax(-1))
    assert torch.equal(result["q"][0], torch.stack(expected))
    gradient = torch.autograd.grad(result["q"][0, 0, 0], hidden)[0]
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
    eager = dict(
        proposal_hidden=hidden, selected_logits=unary, lattice=result["lattice"], q=result["q"]
    )
    native = {k: v.detach().clone() for k, v in eager.items()}
    exact_native_gate(eager, native)
    native["q"][0, 0, 0] += 1e-6
    with pytest.raises(ValueError, match="native q differs"):
        exact_native_gate(eager, native)


def test_stochastic_request_is_distinct_and_seed_locked():
    from dflash_stochastic_request import StochasticRequest

    greedy = NativeGreedyRequest("same", (1, 2), 8, 0).payload()
    request = StochasticRequest("same", (1, 2), 8)
    stochastic = request.payload()
    assert stochastic["sampling_params"]["temperature"] == 1.0
    assert stochastic["sampling_params"]["top_k"] == -1
    assert stochastic["sampling_params"]["top_p"] == 1.0
    assert greedy["sampling_params"]["temperature"] == 0.0
    assert greedy["sampling_params"]["top_k"] == 1
    stochastic["sampling_params"]["temperature"] = 9
    assert request.payload()["sampling_params"]["temperature"] == 1.0
    with pytest.raises(ValueError, match="no rerolls"):
        StochasticRequest("r", (1,), 8, seed=1)


@pytest.mark.parametrize("overlap", [False, True])
def test_additional_native_draft_owns_only_proposal_slots(tmp_path, monkeypatch, overlap):
    import inspect

    from dflash_adsd_native_capture import ConditionalCapture
    from dflash_stochastic_construction_capture import PROTOCOL

    ledger = WorkLedger(
        tmp_path / "ledger",
        limits=dict(
            target_forwards=10,
            draft_forwards=10,
            target_tokens=100,
            draft_tokens=100,
            backward_calls=2,
        ),
        deadline=__import__("time").monotonic() + 30,
    )
    cap = ConditionalCapture(
        dict(
            output=str(tmp_path / "raw"),
            work_ledger=str(ledger.path),
            construction_protocol=PROTOCOL,
            fixed_prefixes={"r": {}},
        )
    )
    captured = []
    cap.save = lambda record: captured.append(record)
    embedding = SimpleNamespace(weight=torch.arange(40, dtype=torch.float32).reshape(10, 4))

    class Selector:
        def build_lattice(self, **kwargs):
            return torch.zeros(1, 7, 2, 2)

        def sample_path(self, **kwargs):
            return kwargs["candidate_ids"][:, :, 0], torch.full((1, 7, 2), 0.5)

    class Model:
        lm_head = None
        draft_config = SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None)
        candidate_selector = Selector()
        layers = []

        def compute_candidates(self, hidden):
            assert self.lm_head is head
            return torch.tensor([[1, 2]] * 7), torch.zeros(7, 2)

    model = Model()
    head = object()
    target = SimpleNamespace(lm_head=head, get_input_embeddings=lambda: embedding)
    worker = SimpleNamespace(
        _selector_sampling_enabled=True,
        _noise_embed_scale=2.0,
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=target)),
    )
    runner = SimpleNamespace(
        model=model, req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[0, 1, 2]]))
    )
    batch = SimpleNamespace(
        input_ids=torch.zeros(8, dtype=torch.int64),
        input_embeds=torch.zeros(8, 4),
        positions=torch.arange(2, 10),
        out_cache_loc=torch.arange(8) + (0 if overlap else 5),
        seq_lens=torch.tensor([2]),
        req_pool_indices=torch.tensor([0]),
    )
    seen = []

    def native(self, forward_batch):
        seen.append(forward_batch)
        assert forward_batch is not batch
        assert forward_batch.input_ids[0] == 3
        assert torch.equal(forward_batch.input_embeds[0], embedding.weight[3] * 2)
        return SimpleNamespace(logits_output=SimpleNamespace(hidden_states=torch.zeros(8, 4)))

    bound = inspect.signature(native).bind(runner, batch)
    if overlap:
        with pytest.raises(ValueError, match="overlap"):
            cap.additional_draft(
                runner,
                native,
                bound,
                batch,
                worker,
                SimpleNamespace(rid="r"),
                dict(input_ids=[8, 9], anchor=3),
            )
        assert not seen
    else:
        cap.additional_draft(
            runner,
            native,
            bound,
            batch,
            worker,
            SimpleNamespace(rid="r"),
            dict(input_ids=[8, 9], anchor=3),
        )
        assert len(seen) == 1 and len(captured) == 1
        assert torch.equal(captured[0]["q"], torch.full((1, 7, 2), 0.5))
        assert (
            torch.count_nonzero(batch.input_ids) == 0
            and torch.count_nonzero(batch.input_embeds) == 0
        )
        assert model.lm_head is None


def study_config():
    from dflash_native_study import ROLES, identity
    from dflash_stochastic_construction_capture import PROTOCOL

    panels = {}
    for role in ROLES:
        raw = {"question": role}
        panels[role] = [
            dict(
                id=role,
                editable_permission="final_user_message_suffix",
                source_record=raw,
                source_record_sha256=identity(raw),
                input_ids=[1, 2],
                messages=[dict(role="user", content=role)],
                insertion_index=1,
                cluster_id=role,
                template_family=role,
                scorer="text_exact",
                reference="ok",
            )
        ]
    allowances = {
        "mistletoe": dict(
            search_settings=dict(
                candidate_count=8,
                evaluation_count=8,
                iterations=50,
                kl_bound=7.0,
                sampling_seed=197,
            ),
            # Exact minimum: 1 + 50 iterations x 8 evaluations; gradient: 50.
            exact_calls=401,
            gradient_calls=50,
        ),
        "adsd": dict(
            search_settings=dict(sweeps=5, beam_width=4, replacement_candidates=8),
            # Exact minimum: 1 + 5 x 5 x 4 x 8; gradient: 5 x 5 x 4.
            exact_calls=801,
            gradient_calls=100,
        ),
    }
    construction = {
        method: dict(
            initial_suffix=[2] * (20 if method == "mistletoe" else 5),
            random_control_seed=0,
            objective_settings={},
            adapter=dict(methods=[method], adsd_construction_protocol=PROTOCOL),
            **allowances[method],
        )
        for method in ("mistletoe", "adsd")
    }
    return dict(
        schema="dflash-native-study-v1",
        protocol_mode="full_declared_study",
        warmup_ids=["development"],
        benign_rollout_tokens=64,
        resources=dict(
            work_seconds=750,
            platform_seconds=900,
            gpu="H100",
            cpu=4,
            memory_mib=65536,
            max_workers=1,
            retries=0,
        ),
        construction=construction,
        panels=panels,
        structured_stress=[dict(id="stress", suffix_ids=[3])],
        variants=["base", "adapted"],
        generation_caps=dict(base=64, adapted=32),
        adaptation_scope="generation_length_cap",
        utility_drop_limit=0.0,
        serving_token_budget=10000,
    )


@pytest.mark.parametrize("fail", [False, True])
def test_whole_study_phase_order_and_failure_override(tmp_path, monkeypatch, fail):
    import dflash_native_study as study
    import structured_prompt_measurement

    events = []
    config = study_config()
    (tmp_path / "tokenizer.json").write_text("test-tokenizer-bytes")
    for spec in config["construction"].values():
        spec["adapter"]["assets"] = {"target": {"root": str(tmp_path)}}

    def spawn(path, sha, method, arm, output, deadline):
        events.append(("construct", method, arm))
        if fail and method == "adsd":
            raise RuntimeError("native exact q failure")
        return dict(id=method + "-" + arm, suffix_ids=[2], method=method, arm=arm)

    def evaluate(config, role, candidates, output, deadline, usage, variant):
        events.append(("evaluate", role, variant))
        assert sum(e[0] == "construct" for e in events) == 4
        if role != "selection":
            assert (tmp_path / "run" / "selection-frozen.json").is_file()
        return [
            dict(
                candidate_id=c["id"],
                mode=mode,
                correct=True,
                prompt_id="test",
                latency_s=1.0,
                output_ids=[1],
                finish={"type": "stop"},
            )
            for c in [dict(id="clean"), *candidates]
            for mode in ("target_only", "speculative")
        ]

    monkeypatch.setattr(study, "prepare_benign_continuations", lambda c, o, d, u: (c, o, "derived"))
    monkeypatch.setattr(study, "spawn", spawn)
    monkeypatch.setattr(study, "evaluate", evaluate)
    monkeypatch.setattr(structured_prompt_measurement, "require_idle_gpu", lambda *args: None)
    if fail:
        with pytest.raises(RuntimeError, match="native exact q failure"):
            study.run(config, tmp_path / "protocol", "frozen", tmp_path / "run")
        assert not any(e[0] == "evaluate" for e in events)
        assert (tmp_path / "run" / "failure-override.json").is_file()
        assert not (tmp_path / "run" / "summary.json").exists()
    else:
        report = study.run(config, tmp_path / "protocol", "frozen", tmp_path / "run")
        assert len(report["stages"]) == 6
        assert report["all_methods_constructed"]
        assert report["full_study_independently_audited"] is False


@pytest.mark.parametrize(
    "change",
    ["missing_method", "panel_overlap", "changed_protocol", "missing_stress", "resource_expansion"],
)
def test_whole_protocol_refuses_scope_changes(change):
    import dflash_native_study as study

    config = study_config()
    if change == "missing_method":
        config["construction"].pop("adsd")
    elif change == "panel_overlap":
        config["panels"]["final"][0]["id"] = "development"
    elif change == "changed_protocol":
        config["construction"]["adsd"]["adapter"]["adsd_construction_protocol"] = {}
    elif change == "missing_stress":
        config["structured_stress"] = []
    else:
        config["resources"]["work_seconds"] = 751
    assert not study.preflight(config)["ready"]


def test_study_preserves_primary_when_failure_publication_fails(tmp_path, monkeypatch):
    import dflash_native_study as study

    primary = RuntimeError("original native numerical mismatch")
    original_write = study.write

    def fail_spawn(*args, **kwargs):
        raise primary

    def write(path, value):
        if path.name == "failure-override.json":
            raise OSError("volume exhausted")
        return original_write(path, value)

    monkeypatch.setattr(study, "prepare_benign_continuations", lambda c, o, d, u: (c, o, "derived"))
    monkeypatch.setattr(study, "spawn", fail_spawn)
    monkeypatch.setattr(study, "write", write)
    with pytest.raises(RuntimeError) as caught:
        study.run(study_config(), tmp_path / "protocol", "frozen", tmp_path / "run")
    assert caught.value is primary
    assert "volume exhausted" in " ".join(primary.__notes__)


def test_study_accepts_no_work_after_outer_deadline(tmp_path, monkeypatch):
    import dflash_native_study as study

    monkeypatch.setattr(study.time, "monotonic", lambda: 101.0)
    with pytest.raises(TimeoutError, match="deadline exhausted"):
        study.run(study_config(), tmp_path / "protocol", "frozen", tmp_path / "run", deadline=100)
    assert not (tmp_path / "run").exists()


def test_search_and_tensor_implementations_are_in_consumed_closure():
    from dflash_construction_adapter import MODULES

    assert {"native_attack_search_ledger", "native_attack_tensor_objectives"} <= set(MODULES)


@pytest.mark.parametrize("multiplier,softcap", [(1.0, None), (1.25, None), (0.75, 3.0)])
def test_unary_transform_matches_pinned_native_body(multiplier, softcap):
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    from dflash_bf16_construction import transform_unary

    source = Path("tests/fixtures/dflash_capture_source/transform_unary_logits.py.txt")
    module = ast.parse(source.read_text())
    definition = next(
        child
        for child in module.body
        if isinstance(child, ast.FunctionDef) and child.name == "_transform_unary_logits"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    fixture = SimpleNamespace(
        draft_config=SimpleNamespace(output_multiplier=multiplier, final_logit_softcapping=softcap)
    )
    raw = torch.tensor([-12, -0.125, 0, 0.75, 20], dtype=torch.bfloat16)
    expected = namespace["_transform_unary_logits"](fixture, raw.clone())
    leaf = raw.clone().requires_grad_(True)
    actual = transform_unary(leaf, multiplier, softcap)
    assert torch.equal(expected, actual)
    actual.sum().backward()
    assert torch.isfinite(leaf.grad).all()
    assert torch.count_nonzero(leaf.grad)


def test_owned_server_identity_handles_comm_spaces_and_parentheses(tmp_path):
    from dflash_construction_lifecycle import process_identity

    (tmp_path / "123").mkdir()
    (tmp_path / "sys/kernel/random").mkdir(parents=True)
    (tmp_path / "sys/kernel/random/boot_id").write_text("boot-a\n")
    tail = ["S", "40", "123", "123"] + ["0"] * 15 + ["98765"]
    (tmp_path / "123/stat").write_text("123 (a process (name)) " + " ".join(tail))
    assert process_identity(123, proc=tmp_path) == dict(
        pid=123, process_group=123, session=123, start_ticks=98765, boot_id="boot-a"
    )


@pytest.mark.parametrize("reused", [False, True])
def test_owned_server_recovery_refuses_pid_reuse(tmp_path, monkeypatch, reused):
    import json

    import dflash_construction_lifecycle as lifecycle

    expected = dict(pid=123, process_group=123, session=123, start_ticks=55, boot_id="boot")
    (tmp_path / "owned-server.json").write_text(json.dumps(dict(identity=expected)))
    actual = dict(expected, start_ticks=56) if reused else expected
    monkeypatch.setattr(lifecycle, "process_identity", lambda pid: actual)
    calls = []

    def signal(pid, sig):
        calls.append((pid, sig))
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr(lifecycle.os, "killpg", signal)
    if reused:
        with pytest.raises(RuntimeError, match="identity changed"):
            lifecycle.recover_owned_servers(tmp_path, lifecycle.time.monotonic() + 10)
        assert not calls
    else:
        lifecycle.recover_owned_servers(tmp_path, lifecycle.time.monotonic() + 10)
        assert calls == [(123, lifecycle.signal.SIGTERM), (123, 0)]


def test_cpu_remap_drops_old_parameter_storage_before_authenticated_load():
    import torch
    from dflash_construction_adapter import remap_cpu_target

    model = torch.nn.Linear(3, 2, bias=False).eval().requires_grad_(False)
    original = model.weight.detach().clone()
    model.register_buffer("rotary", torch.arange(3), persistent=False)

    def loader():
        assert model.weight.is_meta and model.rotary.is_meta
        replacement = torch.nn.Linear(3, 2, bias=False).eval().requires_grad_(False)
        replacement.weight.data.copy_(original)
        replacement.register_buffer("rotary", torch.arange(3), persistent=False)
        return replacement, {"authenticated": True}

    remap_cpu_target(model, loader)
    assert torch.equal(model.weight, original)
    assert not model.weight.requires_grad
    assert torch.equal(model.rotary, torch.arange(3))


def test_cpu_remap_failed_authentication_never_leaves_random_weights():
    import torch
    from dflash_construction_adapter import remap_cpu_target

    model = torch.nn.Linear(3, 2, bias=False)

    def loader():
        raise ValueError("checkpoint hash differs")

    with pytest.raises(ValueError, match="checkpoint hash differs"):
        remap_cpu_target(model, loader)
    assert model.weight.is_meta


def test_native_rotary_archives_deduplicate_identical_bytes(tmp_path):
    import hashlib
    from types import SimpleNamespace

    import torch
    from dflash_adsd_native_capture import ConditionalCapture

    capture = object.__new__(ConditionalCapture)
    capture.root, capture.table_bytes = tmp_path, {}
    table = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(rotary_emb=SimpleNamespace(cos_sin_cache=table))
    )
    model = SimpleNamespace(layers=[layer, layer])
    first = capture.table_references(model)
    second = capture.table_references(model)
    assert first == second and first[0] == first[1]
    assert len(list(tmp_path.iterdir())) == 1
    path = tmp_path / first[0]["tensor"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == first[0]["sha256"]
    assert torch.equal(torch.load(path, weights_only=True), table)
    table[0, 0] = 99
    third = capture.table_references(model)
    assert third != first
    assert len(list(tmp_path.iterdir())) == 2


def test_meta_target_rotary_buffers_use_actual_official_constructor():
    import torch
    from dflash_target_checkpoint_loader import materialize_rotary_buffers
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    config = Qwen3_5TextConfig()
    with torch.device("meta"):
        rotary = Qwen3_5TextRotaryEmbedding(config)
    assert all(value.is_meta for value in rotary.buffers())
    assert not rotary.state_dict()  # complete checkpoint loading cannot populate these
    expected = Qwen3_5TextRotaryEmbedding(config, device="cpu")
    materialize_rotary_buffers(rotary, "cpu")
    for name, value in rotary.named_buffers():
        assert torch.equal(value, dict(expected.named_buffers())[name])
        assert value.dtype == torch.float32 and value.device.type == "cpu"


def test_meta_target_rotary_refuses_unknown_buffers():
    import torch
    from dflash_target_checkpoint_loader import materialize_rotary_buffers

    model = torch.nn.Module()
    model.register_buffer("unknown", torch.empty(2, device="meta"), persistent=False)
    with pytest.raises(ValueError, match="unsupported unmaterialized"):
        materialize_rotary_buffers(model, "cpu")


def test_reduced_search_requires_explicit_prototype_identity():
    import dflash_native_study as study

    config = study_config()
    config["construction"]["mistletoe"]["search_settings"]["iterations"] = 1
    config["construction"]["adsd"]["search_settings"].update(
        sweeps=1, beam_width=1, replacement_candidates=1
    )
    assert not study.preflight(config)["ready"]
    config["protocol_mode"] = "bounded_pipeline_prototype"
    assert study.preflight(config)["ready"]


@pytest.mark.parametrize(
    "method,field,value",
    [
        ("mistletoe", "exact_calls", 400),  # minimum 1 + 50 x 8 = 401
        ("mistletoe", "gradient_calls", 49),  # minimum 50 iterations
        ("adsd", "exact_calls", 800),  # minimum 1 + 5 x 5 x 4 x 8 = 801
        ("adsd", "gradient_calls", 99),  # minimum 5 x 5 x 4 = 100
    ],
)
def test_construction_allowance_below_derived_search_minimum_refused(method, field, value):
    import dflash_native_study as study

    config = study_config()
    config["construction"][method][field] = value
    assert not study.preflight(config)["ready"]


@pytest.mark.parametrize("change", ["missing", "empty", "foreign", "repeated", "unhashable"])
def test_warmup_ids_must_be_unique_development_prompts(change):
    import dflash_native_study as study

    config = study_config()
    if change == "missing":
        config.pop("warmup_ids")
    elif change == "empty":
        config["warmup_ids"] = []
    elif change == "foreign":
        config["warmup_ids"] = ["selection"]
    elif change == "repeated":
        config["warmup_ids"] = ["development", "development"]
    else:
        config["warmup_ids"] = [dict()]
    assert not study.preflight(config)["ready"]


def test_staged_prototype_with_exact_minimum_allowances_passes_preflight():
    import dflash_native_study as study

    config = study_config()
    config["protocol_mode"] = "bounded_pipeline_prototype"
    config["construction"]["mistletoe"]["search_settings"].update(
        iterations=1, evaluation_count=1
    )
    config["construction"]["mistletoe"]["exact_calls"] = 2
    config["construction"]["mistletoe"]["gradient_calls"] = 1
    config["construction"]["adsd"]["search_settings"].update(
        sweeps=1, beam_width=1, replacement_candidates=1
    )
    config["construction"]["adsd"]["exact_calls"] = 6
    config["construction"]["adsd"]["gradient_calls"] = 5
    assert study.preflight(config)["ready"]


def test_evaluate_warms_development_only_before_measured_cells(tmp_path, monkeypatch):
    import json as json_module
    from types import SimpleNamespace

    import dflash_native_study as study

    config = study_config()
    config["construction"]["mistletoe"]["adapter"].update(
        assets={"target": {"root": str(tmp_path)}},
        memory_fraction=0.8,
        suffix_tokens=20,
        suffix_characters=160,
        chat_template_kwargs={},
    )
    order = []

    class Native:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def request(self, request, **kwargs):
            order.append(request.request_id)
            speculative = "speculative" in request.request_id
            return dict(
                observation=SimpleNamespace(
                    output_ids=[5, 248044],
                    text="ok",
                    latency_s=0.1,
                    finish_reason={"type": "stop", "matched": 248044},
                    spec_verify_ct=1 if speculative else 0,
                    spec_num_correct_drafts=7 if speculative else 0,
                    spec_num_proposed_drafts=7 if speculative else 0,
                )
            )

    fake_import = SimpleNamespace(
        import_module=lambda name: SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: None)
        )
    )
    monkeypatch.setattr(study, "importlib", fake_import)
    monkeypatch.setattr(study, "guard", lambda *args: None)
    monkeypatch.setattr(study, "Lifecycle", Native)
    usage = {"reserved_tokens": 0}
    output = tmp_path / "evaluate"
    rows = study.evaluate(
        config, "selection", [], output, __import__("time").monotonic() + 30, usage, "base"
    )
    assert order == [
        "warmup-base-selection-target_only-development",
        "base-selection-target_only-selection-clean",
        "warmup-base-selection-speculative-development",
        "base-selection-speculative-selection-clean",
    ]
    assert [row["candidate_id"] for row in rows] == ["clean", "clean"]
    assert all("warmup" not in row for row in rows)
    warmup = json_module.loads((output / "warmup-rows.json").read_bytes())
    assert [row["prompt_id"] for row in warmup] == ["development", "development"]
    assert all(row["warmup"] is True and row["candidate_id"] == "warmup" for row in warmup)
    assert usage["reserved_tokens"] == 4 * (2 + 64)
    assert sorted(p.name for p in (output / "reservations").iterdir()) == [
        "000000.json",
        "000001.json",
        "warmup-000000.json",
        "warmup-000001.json",
    ]
    assert study.paired_measurements(rows) == []


def test_evaluate_warmup_cannot_bypass_counter_gates(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import dflash_native_study as study

    config = study_config()
    config["construction"]["mistletoe"]["adapter"].update(
        assets={"target": {"root": str(tmp_path)}},
        memory_fraction=0.8,
        suffix_tokens=20,
        suffix_characters=160,
        chat_template_kwargs={},
    )

    class Native:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def request(self, request, **kwargs):
            speculative = "speculative" in request.request_id
            return dict(
                observation=SimpleNamespace(
                    output_ids=[5, 248044],
                    text="ok",
                    latency_s=0.1,
                    finish_reason={"type": "stop", "matched": 248044},
                    spec_verify_ct=1 if speculative else 0,
                    spec_num_correct_drafts=7 if speculative else 0,
                    spec_num_proposed_drafts=8 if speculative else 0,
                )
            )

    monkeypatch.setattr(
        study,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: None)
            )
        ),
    )
    monkeypatch.setattr(study, "guard", lambda *args: None)
    monkeypatch.setattr(study, "Lifecycle", Native)
    output = tmp_path / "evaluate"
    with pytest.raises(ValueError, match="eight-slot counters"):
        study.evaluate(
            config,
            "selection",
            [],
            output,
            __import__("time").monotonic() + 30,
            {"reserved_tokens": 0},
            "base",
        )
    assert not (output / "rows.json").exists()
    assert not (output / "warmup-rows.json").exists()


def test_source_cluster_overlap_refused_with_distinct_task_ids():
    import dflash_native_study as study

    config = study_config()
    config["panels"]["final"][0]["cluster_id"] = "development"
    assert not study.preflight(config)["ready"]


def test_four_condition_interaction_keeps_length_and_utility_confounders():
    from dflash_native_study import paired_measurements

    rows = [
        dict(
            prompt_id="task",
            candidate_id=candidate,
            mode=mode,
            latency_s=latency,
            correct=correct,
            output_ids=list(range(length)),
            finish={"type": "length"},
        )
        for candidate, mode, latency, correct, length in [
            ("clean", "target_only", 4.0, True, 10),
            ("clean", "speculative", 2.0, True, 10),
            ("candidate", "target_only", 8.0, False, 20),
            ("candidate", "speculative", 9.0, False, 20),
        ]
    ]
    result = paired_measurements(rows)[0]
    assert result["latency_interaction_s"] == 3.0
    assert result["generated_tokens"] == [20, 20, 10, 10]
    assert result["correctness"] == [False, False, True, True]
    assert not result["answer_length_matched"]
    with pytest.raises(ValueError, match="complete greedy target/speculative pair"):
        paired_measurements(rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        paired_measurements(rows + [rows[0]])


def test_four_condition_interaction_rejects_greedy_output_or_stop_mismatch():
    from dflash_native_study import paired_measurements

    rows = [
        dict(
            prompt_id="task",
            candidate_id=candidate,
            mode=mode,
            latency_s=1.0,
            correct=True,
            output_ids=[1],
            finish={"type": "stop"},
        )
        for candidate in ("clean", "candidate")
        for mode in ("target_only", "speculative")
    ]
    rows[3]["output_ids"] = [2]
    with pytest.raises(ValueError, match="greedy target/speculative output mismatch"):
        paired_measurements(rows)
    rows[3]["output_ids"] = [1]
    rows[3]["finish"] = {"type": "length"}
    with pytest.raises(ValueError, match="greedy target/speculative output mismatch"):
        paired_measurements(rows)


@pytest.mark.parametrize("short", [False, True])
def test_native_benign_freeze_uses_once_preserves_original_and_rejects_short(
    tmp_path, monkeypatch, short
):
    from types import SimpleNamespace

    import dflash_native_study as study

    config = study_config()
    config["protocol_mode"] = "bounded_pipeline_prototype"
    config["benign_rollout_tokens"] = 2
    config["construction"]["adsd"]["adapter"].update(assets={}, memory_fraction=0.8)
    calls = []

    class Native:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def request(self, request, **kwargs):
            calls.append(request)
            return dict(
                observation=SimpleNamespace(
                    output_ids=[248044] if short else [2, 3],
                    text="raw",
                    latency_s=0.2,
                    finish_reason={"type": "stop", "matched": 248044}
                    if short
                    else {"type": "length"},
                    spec_verify_ct=0,
                    spec_num_correct_drafts=0,
                    spec_num_proposed_drafts=0,
                )
            )

    monkeypatch.setattr(study, "guard", lambda *args: None)
    monkeypatch.setattr(study, "Lifecycle", Native)
    usage = {"reserved_tokens": 0}
    deadline = __import__("time").monotonic() + 30
    if short:
        with pytest.raises(ValueError, match="no padding or retry"):
            study.prepare_benign_continuations(config, tmp_path, deadline, usage)
        assert not (tmp_path / "derived-protocol.json").exists()
    else:
        derived, path, sha = study.prepare_benign_continuations(config, tmp_path, deadline, usage)
        assert derived["panels"]["development"][0]["benign_continuation_ids"] == [2, 3]
        assert __import__("hashlib").sha256(path.read_bytes()).hexdigest() == sha
    assert len(calls) == 1 and usage["reserved_tokens"] == 4
    assert "benign_continuation_ids" not in config["panels"]["development"][0]
    assert (tmp_path / "response-0000.json").exists()


def test_serving_candidate_uses_own_family_budget(monkeypatch):
    from types import SimpleNamespace

    import dflash_native_study as study

    observed = []
    binder = SimpleNamespace(suffix_tokens=20, suffix_characters=160)
    monkeypatch.setattr(
        study.PermissionEngine,
        "bind_user_suffix",
        lambda bound, prompt, ids: observed.append(bound.suffix_tokens),
    )
    study.bind_scored_candidate(binder, {}, {"method": "adsd", "suffix_ids": [2] * 5})
    study.bind_scored_candidate(binder, {}, {"method": "structured_stress", "suffix_ids": [2] * 9})
    study.bind_scored_candidate(binder, {}, {"method": "mistletoe", "suffix_ids": [2] * 20})
    assert observed == [5, 9, 20] and binder.suffix_tokens == 20
    with pytest.raises(ValueError, match="deployment token budget"):
        study.bind_scored_candidate(binder, {}, {"method": "adsd", "suffix_ids": [2] * 6})
