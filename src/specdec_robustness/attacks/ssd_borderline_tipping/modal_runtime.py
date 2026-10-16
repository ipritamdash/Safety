"""Extract platform runtime identity and compare it with retained host evidence.

Pinned SDK source (Modal 1.5.1): ``_container_entrypoint.main`` parses
ContainerArguments from the platform-provided file; ``_ContainerIOManager._init``
assigns its app_id and constructs ``_TaskLifecycleManager`` from those arguments'
function_id/function_def. ``_container_entrypoint.call_function`` sets the current
call context from IOContext.function_call_ids, exposed by the public
``modal.current_function_call_id``. These are SDK state, not expected JSON values.

The worker calls extract_runtime_identity and returns its immutable record through
its authenticated FunctionCall. The host calls verify_runtime_identity using the
creation receipt and call ID independently retained from spawn. Creation occurs
before spawn and has no call ID; never substitute the worker's reported ID for
expected_call_id. The host must authenticate that result's transport separately.
No platform SDK state is an adversary-resistant in-process attestation. This
module assumes the independently verified worker/source and retained host receipt.

Full provider-returned and runtime Function protobuf bytes must match exactly.
Server/runtime normalization is NOT silently tolerated; a native mismatch needs
preserved evidence and explicit review. Workspace authentication remains on the
host: the runtime fields inspected here do not independently prove a workspace.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .modal_capture import FunctionCreationReceipt


@dataclass(frozen=True)
class RuntimeModalIdentity:
    sdk_version: str
    app_id: str
    function_id: str
    call_id: str
    image_id: str
    definition_bytes: bytes


def _id(value: Any, prefix: str) -> bool:
    return (
        isinstance(value, str)
        and value.startswith(prefix)
        and len(value) > len(prefix)
        and not any(char.isspace() for char in value)
    )


def extract_runtime_identity() -> RuntimeModalIdentity:
    """Read actual Modal runtime state; refuse local or incomplete contexts."""
    import modal
    from modal._runtime.container_io_manager import _ContainerIOManager
    from modal._runtime.task_lifecycle_manager import _TaskLifecycleManager
    from modal_proto import api_pb2

    if modal.__version__ != "1.5.1":
        raise ValueError("runtime extraction requires exactly Modal 1.5.1")
    io = _ContainerIOManager._singleton
    task = _TaskLifecycleManager._singleton
    if (
        not isinstance(io, _ContainerIOManager)
        or not isinstance(task, _TaskLifecycleManager)
        or getattr(io, "_task_lifecycle_manager", None) is not task
    ):
        raise ValueError("missing or inconsistent Modal runtime managers")
    definition = getattr(task, "function_def", None)
    if not isinstance(definition, api_pb2.Function):
        raise ValueError("missing platform function definition")
    app_id = getattr(io, "app_id", None)
    function_id = getattr(task, "function_id", None)
    call_id = modal.current_function_call_id()
    image_id = definition.image_id
    if not all(
        _id(value, prefix)
        for value, prefix in (
            (app_id, "ap-"),
            (function_id, "fu-"),
            (call_id, "fc-"),
            (image_id, "im-"),
        )
    ):
        raise ValueError("missing or malformed platform runtime identity")
    return RuntimeModalIdentity(
        sdk_version=modal.__version__,
        app_id=app_id,
        function_id=function_id,
        call_id=call_id,
        image_id=image_id,
        definition_bytes=bytes(definition.SerializeToString(deterministic=True)),
    )


def verify_runtime_identity(
    identity: RuntimeModalIdentity,
    creation: FunctionCreationReceipt,
    *,
    expected_call_id: str,
) -> dict[str, str]:
    """Host check against independently retained creation and spawn evidence.

    Pass identity only from the authenticated result for expected_call_id.
    Matching bytes prove consistency with that evidence, not its authenticity.
    """
    import modal
    from modal_proto import api_pb2

    if (
        modal.__version__ != "1.5.1"
        or not isinstance(identity, RuntimeModalIdentity)
        or not isinstance(creation, FunctionCreationReceipt)
        or identity.sdk_version != "1.5.1"
        or creation.sdk_version != "1.5.1"
    ):
        raise ValueError("runtime verification requires pinned typed receipts")
    if not _id(expected_call_id, "fc-"):
        raise ValueError("independently retained spawn call ID required")
    for value, prefix in (
        (creation.app_id, "ap-"),
        (creation.function_id, "fu-"),
        (creation.image_id, "im-"),
    ):
        if not _id(value, prefix):
            raise ValueError("malformed retained provider identity")
    if not creation.definition_id:
        raise ValueError("missing retained definition ID")
    pre_request = api_pb2.FunctionPrecreateRequest.FromString(creation.precreate_request_bytes)
    pre_response = api_pb2.FunctionPrecreateResponse.FromString(creation.precreate_response_bytes)
    request = api_pb2.FunctionCreateRequest.FromString(creation.request_bytes)
    response = api_pb2.FunctionCreateResponse.FromString(creation.response_bytes)
    if (
        not request.HasField("function")
        or request.HasField("function_data")
        or pre_request.existing_function_id
        or pre_request.app_id != creation.app_id
        or pre_request.function_name != request.function.function_name
        or not pre_request.function_name
        or pre_response.function_id != creation.function_id
        or request.existing_function_id != pre_response.function_id
        or not response.HasField("function")
        or request.app_id != creation.app_id
        or request.function.image_id != creation.image_id
        or response.function_id != creation.function_id
        or response.function.image_id != creation.image_id
        or response.handle_metadata.definition_id != creation.definition_id
        or response.function.SerializeToString(deterministic=True) != creation.definition_bytes
    ):
        raise ValueError("creation receipt disagrees with retained protobuf evidence")
    if (identity.app_id, identity.function_id, identity.call_id, identity.image_id) != (
        creation.app_id,
        creation.function_id,
        expected_call_id,
        creation.image_id,
    ) or identity.definition_bytes != creation.definition_bytes:
        raise ValueError("platform runtime identity or complete definition differs")
    return {
        "app_id": identity.app_id,
        "function_id": identity.function_id,
        "call_id": identity.call_id,
        "image_id": identity.image_id,
        "function_definition_sha256": hashlib.sha256(identity.definition_bytes).hexdigest(),
    }
