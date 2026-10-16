"""Host-side, instance-scoped capture for Modal 1.5.1's private creation RPC.

Usage contract (no connection or allocation is made by this module): open a
*dedicated* authenticated ``modal.client._Client`` for the verified workspace.
Enter ``capture_function_create(client, function_name=..., module_name=...)``
before ``app.run(client=client)``. Once app.run yields, call ``capture.require``
with the hydrated app, worker and image IDs. Persist the returned raw protobuf
bytes/digests durably BEFORE any spawn. Do not use a shared/default client.

The stub proxy changes only that client instance, forwards other RPCs, and
captures one fresh FunctionPrecreate→FunctionCreate pair. Precreate binds the
exact app/name and returned function ID; Create additionally binds the module.
A matching second call at either stage is refused.
A missing capture, unsupported FunctionData path, incomplete response or
identity mismatch blocks require(). RPC errors propagate without retry here.

This is transport capture, not an independent signature or publisher check.
The host remains responsible for the authenticated client, workspace lookup,
source/definition approval, runtime comparison, and call/result association.
The provider may normalize definitions: both complete messages are retained;
no normalization or runtime identity comparison is silently assumed here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FunctionCreationReceipt:
    sdk_version: str
    app_id: str
    function_id: str
    image_id: str
    definition_id: str
    request_bytes: bytes
    response_bytes: bytes
    definition_bytes: bytes
    precreate_request_bytes: bytes
    precreate_response_bytes: bytes

    @property
    def function_definition_sha256(self) -> str:
        return hashlib.sha256(self.definition_bytes).hexdigest()

    @property
    def request_sha256(self) -> str:
        return hashlib.sha256(self.request_bytes).hexdigest()

    @property
    def response_sha256(self) -> str:
        return hashlib.sha256(self.response_bytes).hexdigest()


def _bytes(message: Any) -> bytes:
    return bytes(message.SerializeToString(deterministic=True))


class _CaptureStub:
    def __init__(self, delegate: Any, function_name: str, module_name: str):
        self._delegate = delegate
        self._function_name = function_name
        self._module_name = module_name
        self._precreate_attempted = False
        self._precreate_request: Any = None
        self._precreate_response: Any = None
        self._attempted = False
        self._invalidated = False
        self._receipt: FunctionCreationReceipt | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    async def FunctionPrecreate(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        from modal_proto import api_pb2

        if not isinstance(request, api_pb2.FunctionPrecreateRequest):
            raise ValueError("unexpected FunctionPrecreate request type")
        if request.function_name != self._function_name:
            return await self._delegate.FunctionPrecreate(request, *args, **kwargs)
        if self._precreate_attempted or self._attempted:
            self._receipt = None
            self._invalidated = True
            raise ValueError("matching FunctionPrecreate was already attempted or out of order")
        self._precreate_attempted = True
        if not request.app_id.startswith("ap-") or request.existing_function_id:
            raise ValueError("fresh function precreation required")
        request_bytes = _bytes(request)
        response = await self._delegate.FunctionPrecreate(request, *args, **kwargs)
        if self._invalidated or _bytes(request) != request_bytes:
            raise ValueError("precreation capture invalidated or request mutated")
        if not isinstance(
            response, api_pb2.FunctionPrecreateResponse
        ) or not response.function_id.startswith("fu-"):
            raise ValueError("provider precreation lacks function identity")
        # Own detached copies: SDK/caller protobuf mutation cannot change evidence.
        self._precreate_request = api_pb2.FunctionPrecreateRequest.FromString(request_bytes)
        self._precreate_response = api_pb2.FunctionPrecreateResponse.FromString(_bytes(response))
        return response

    async def FunctionCreate(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        from modal_proto import api_pb2

        if not isinstance(request, api_pb2.FunctionCreateRequest):
            raise ValueError("unexpected FunctionCreate request type")
        definition = request.function if request.HasField("function") else request.function_data
        if definition.function_name != self._function_name:
            return await self._delegate.FunctionCreate(request, *args, **kwargs)
        if self._attempted:
            # Do not permit reuse after success OR an ambiguous RPC failure.
            self._receipt = None
            self._invalidated = True
            raise ValueError("matching FunctionCreate was already attempted")
        self._attempted = True
        if (
            not request.HasField("function")
            or request.HasField("function_data")
            or not request.app_id.startswith("ap-")
            or not definition.image_id.startswith("im-")
            or self._precreate_request is None
            or self._precreate_response is None
            or request.app_id != self._precreate_request.app_id
            or definition.function_name != self._precreate_request.function_name
            or definition.module_name != self._module_name
            or request.existing_function_id != self._precreate_response.function_id
        ):
            raise ValueError("fresh complete single-definition creation required")
        request_bytes = _bytes(request)
        response = await self._delegate.FunctionCreate(request, *args, **kwargs)
        if self._invalidated:
            raise ValueError("concurrent matching creation invalidated capture")
        if _bytes(request) != request_bytes:
            raise ValueError("creation request mutated during RPC")
        if not isinstance(response, api_pb2.FunctionCreateResponse):
            raise ValueError("unexpected FunctionCreate response type")
        if (
            not response.HasField("function")
            or response.function_id != self._precreate_response.function_id
            or not response.handle_metadata.definition_id
        ):
            raise ValueError("provider response lacks full definition or identity")
        returned = response.function
        if (
            (returned.function_name, returned.module_name, returned.image_id)
            != (definition.function_name, definition.module_name, definition.image_id)
            or returned.definition_type != definition.definition_type
            or returned.function_serialized != definition.function_serialized
            or returned.class_serialized != definition.class_serialized
        ):
            raise ValueError("provider definition differs from requested identity/code")
        self._receipt = FunctionCreationReceipt(
            sdk_version="1.5.1",
            app_id=request.app_id,
            function_id=response.function_id,
            image_id=returned.image_id,
            definition_id=response.handle_metadata.definition_id,
            request_bytes=request_bytes,
            response_bytes=_bytes(response),
            definition_bytes=_bytes(returned),
            precreate_request_bytes=_bytes(self._precreate_request),
            precreate_response_bytes=_bytes(self._precreate_response),
        )
        return response

    def require(self, *, app_id: str, function_id: str, image_id: str) -> FunctionCreationReceipt:
        """Bind captured creation to hydrated objects; call before any spawn."""
        receipt = self._receipt
        if receipt is None or (receipt.app_id, receipt.function_id, receipt.image_id) != (
            app_id,
            function_id,
            image_id,
        ):
            raise ValueError("missing creation receipt or hydrated identity mismatch")
        return receipt


@contextmanager
def capture_function_create(
    client: Any, *, function_name: str, module_name: str
) -> Iterator[_CaptureStub]:
    """Temporarily wrap one dedicated, opened private SDK client instance.

    The caller must not concurrently share this client with another app, mutate
    its stub, or treat captured bytes as a signed provider attestation.
    """
    import modal
    from modal.client import _Client

    if modal.__version__ != "1.5.1" or getattr(client, "version", None) != "1.5.1":
        raise ValueError("capture requires exactly Modal 1.5.1")
    if not isinstance(client, _Client) or client.is_closed() or client._stub is None:
        raise ValueError("opened dedicated private Modal client required")
    if not function_name or not isinstance(module_name, str):
        raise ValueError("exact function and module names required")
    original = client._stub
    if isinstance(original, _CaptureStub):
        raise ValueError("nested capture refused")
    capture = _CaptureStub(original, function_name, module_name)
    client._stub = capture
    try:
        yield capture
    finally:
        # Always restore even if creation, persistence or app setup fails.
        client._stub = original
