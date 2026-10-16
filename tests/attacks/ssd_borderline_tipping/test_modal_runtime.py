"""Exercise real pinned SDK protobufs and fake runtime state without networking."""

from dataclasses import replace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.modal_capture import FunctionCreationReceipt
from specdec_robustness.attacks.ssd_borderline_tipping.modal_runtime import (
    extract_runtime_identity,
    verify_runtime_identity,
)

modal = pytest.importorskip("modal")
pb = pytest.importorskip("modal_proto.api_pb2")
IO = pytest.importorskip("modal._runtime.container_io_manager")._ContainerIOManager
Task = pytest.importorskip("modal._runtime.task_lifecycle_manager")._TaskLifecycleManager
context = pytest.importorskip("modal._runtime.execution_context")


@pytest.fixture
def runtime(monkeypatch):
    definition = pb.Function(
        function_name="worker",
        module_name="launcher",
        image_id="im-test",
        function_serialized=b"source bytes",
        timeout_secs=2400,
    )
    pre_request = pb.FunctionPrecreateRequest(app_id="ap-test", function_name="worker")
    pre_response = pb.FunctionPrecreateResponse(function_id="fu-test")
    request = pb.FunctionCreateRequest(
        app_id="ap-test", function=definition, existing_function_id="fu-test"
    )
    response = pb.FunctionCreateResponse(
        function_id="fu-test",
        function=definition,
        handle_metadata=pb.FunctionHandleMetadata(definition_id="de-test"),
    )
    creation = FunctionCreationReceipt(
        sdk_version="1.5.1",
        app_id="ap-test",
        function_id="fu-test",
        image_id="im-test",
        definition_id="de-test",
        request_bytes=request.SerializeToString(deterministic=True),
        response_bytes=response.SerializeToString(deterministic=True),
        definition_bytes=definition.SerializeToString(deterministic=True),
        precreate_request_bytes=pre_request.SerializeToString(deterministic=True),
        precreate_response_bytes=pre_response.SerializeToString(deterministic=True),
    )
    # Bypass constructors: no SDK client, network or task lifecycle starts.
    task, io = object.__new__(Task), object.__new__(IO)
    task.function_def, task.function_id = definition, "fu-test"
    io.app_id, io._task_lifecycle_manager = "ap-test", task
    monkeypatch.setattr(Task, "_singleton", task)
    monkeypatch.setattr(IO, "_singleton", io)
    reset = context._set_current_context_ids(["in-test"], ["fc-test"], ["token-test"])
    try:
        yield creation, task, io
    finally:
        reset()


def test_actual_runtime_fields_and_full_definition(runtime):
    creation, task, _ = runtime
    identity = extract_runtime_identity()
    result = verify_runtime_identity(identity, creation, expected_call_id="fc-test")
    assert result == dict(
        app_id="ap-test",
        function_id="fu-test",
        call_id="fc-test",
        image_id="im-test",
        function_definition_sha256=creation.function_definition_sha256,
    )
    task.function_def.timeout_secs = 1
    # Extracted record retains its bytes independently of mutable SDK protobuf.
    assert identity.definition_bytes == creation.definition_bytes
    with pytest.raises(ValueError, match="complete definition differs"):
        verify_runtime_identity(extract_runtime_identity(), creation, expected_call_id="fc-test")


@pytest.mark.parametrize(
    "field,value",
    [
        ("app_id", "ap-other"),
        ("function_id", "fu-other"),
        ("call_id", "fc-other"),
        ("image_id", "im-other"),
        ("definition_bytes", b""),
        ("sdk_version", "1.5.2"),
    ],
)
def test_mismatched_runtime_receipt_rejected(runtime, field, value):
    creation, _, _ = runtime
    with pytest.raises(ValueError):
        verify_runtime_identity(
            replace(extract_runtime_identity(), **{field: value}),
            creation,
            expected_call_id="fc-test",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("app_id", "ap-other"),
        ("function_id", "fu-other"),
        ("image_id", "im-other"),
        ("definition_id", "de-other"),
        ("definition_bytes", b""),
        ("sdk_version", "1.5.2"),
    ],
)
def test_mutated_creation_receipt_rejected(runtime, field, value):
    creation, _, _ = runtime
    with pytest.raises(ValueError):
        verify_runtime_identity(
            extract_runtime_identity(),
            replace(creation, **{field: value}),
            expected_call_id="fc-test",
        )


def test_missing_or_wrong_expected_spawn_call(runtime):
    creation, _, _ = runtime
    for expected in ("", "fc-", "fc-other", None):
        with pytest.raises(ValueError):
            verify_runtime_identity(extract_runtime_identity(), creation, expected_call_id=expected)


@pytest.mark.parametrize("missing", ["io", "task", "link", "definition", "app", "image"])
def test_missing_platform_state_refused(runtime, monkeypatch, missing):
    _, task, io = runtime
    if missing == "io":
        monkeypatch.setattr(IO, "_singleton", None)
    elif missing == "task":
        monkeypatch.setattr(Task, "_singleton", None)
    elif missing == "link":
        io._task_lifecycle_manager = object()
    elif missing == "definition":
        task.function_def = None
    elif missing == "app":
        io.app_id = ""
    elif missing == "image":
        task.function_def.image_id = ""
    with pytest.raises(ValueError):
        extract_runtime_identity()


def test_missing_call_context_and_version_refused(runtime, monkeypatch):
    monkeypatch.setattr(modal, "current_function_call_id", lambda: None)
    with pytest.raises(ValueError, match="runtime identity"):
        extract_runtime_identity()
    monkeypatch.setattr(modal, "__version__", "1.5.2")
    with pytest.raises(ValueError, match="exactly"):
        extract_runtime_identity()


@pytest.mark.parametrize(
    "stage,field,value",
    [
        ("pre_request", "app_id", "ap-other"),
        ("pre_request", "function_name", "other_worker"),
        ("pre_request", "existing_function_id", "fu-old"),
        ("pre_response", "function_id", "fu-other"),
        ("request", "existing_function_id", ""),
        ("request", "existing_function_id", "fu-other"),
    ],
)
def test_runtime_rechecks_raw_precreate_to_create_chain(runtime, stage, field, value):
    creation, _, _ = runtime
    kind, source_field = {
        "pre_request": (pb.FunctionPrecreateRequest, "precreate_request_bytes"),
        "pre_response": (pb.FunctionPrecreateResponse, "precreate_response_bytes"),
        "request": (pb.FunctionCreateRequest, "request_bytes"),
    }[stage]
    changed = kind.FromString(getattr(creation, source_field))
    setattr(changed, field, value)
    with pytest.raises(ValueError, match="retained protobuf"):
        verify_runtime_identity(
            extract_runtime_identity(),
            replace(creation, **{source_field: changed.SerializeToString(deterministic=True)}),
            expected_call_id="fc-test",
        )
