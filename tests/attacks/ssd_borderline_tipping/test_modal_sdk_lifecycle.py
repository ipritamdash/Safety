"""Real Modal 1.5.1 loader lifecycle with fake transport and no allocation.

Only dependencies and RPC responses are fixtures. The SDK itself constructs
Precreate/Create requests, carries the precreated ID, and hydrates the worker.
This does not establish what a real Modal server returns in its definition.
"""

import asyncio
import socket

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.modal_capture import (
    capture_function_create,
)

modal = pytest.importorskip("modal")
pb = pytest.importorskip("modal_proto.api_pb2")
_App = pytest.importorskip("modal.app")._App
_Client = pytest.importorskip("modal.client")._Client
LoadContext = pytest.importorskip("modal._load_context").LoadContext
TaskContext = pytest.importorskip("modal._utils.async_utils").TaskContext
RunningApp = pytest.importorskip("modal.running_app").RunningApp
create_all_objects = pytest.importorskip("modal.runner")._create_all_objects


def test_real_sdk_precreate_create_and_hydration(monkeypatch):
    assert modal.__version__ == "1.5.1", "this regression requires the pinned SDK"

    def forbid_network(*args, **kwargs):
        raise AssertionError("offline lifecycle test attempted to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid_network)
    monkeypatch.setattr(_Client, "_open", forbid_network)
    monkeypatch.setattr(_Client, "_get_channel", forbid_network)
    calls = []

    class Transport:
        async def FunctionPrecreate(self, request):
            calls.append(("precreate", request.SerializeToString(deterministic=True)))
            assert request.app_id == "ap-offline"
            assert request.existing_function_id == ""
            return pb.FunctionPrecreateResponse(
                function_id="fu-fresh", handle_metadata=pb.FunctionHandleMetadata()
            )

        async def FunctionCreate(self, request):
            calls.append(("create", request.SerializeToString(deterministic=True)))
            assert request.app_id == "ap-offline"
            # Actual runner.py supplies this ID even for a newly created app.
            assert request.existing_function_id == "fu-fresh"
            return pb.FunctionCreateResponse(
                function_id="fu-fresh",
                function=request.function,
                handle_metadata=pb.FunctionHandleMetadata(definition_id="de-offline"),
            )

    async def exercise():
        client = _Client("https://api.modal.com", pb.CLIENT_TYPE_CLIENT, None)
        transport = Transport()
        client._stub = transport
        app = _App("offline-capture-regression", include_source=False)

        @app.function(serialized=True, include_source=False)
        def worker():
            raise AssertionError("the offline lifecycle test must never execute the worker")

        image_ids = []
        for index, dependency in enumerate(worker.deps()):
            # Hydrate synthetic image/mount handles so the real resolver need
            # not build, upload, or allocate any dependency.
            assert dependency._type_prefix in {"im", "mo"}
            metadata = (
                pb.ImageMetadata() if dependency._type_prefix == "im" else pb.MountHandleMetadata()
            )
            dependency._hydrate(f"{dependency._type_prefix}-offline{index}", client, metadata)
            dependency._skip_reload = True
            if dependency._type_prefix == "im":
                image_ids.append(dependency.object_id)
        assert len(image_ids) == 1
        running_app = RunningApp("ap-offline")
        async with TaskContext() as task_context:
            context = LoadContext(
                client=client,
                app_id=running_app.app_id,
                environment_name="main",
                task_context=task_context,
            )
            with capture_function_create(
                client,
                function_name=worker._info.function_name,
                module_name=worker._info.module_name or "",
            ) as capture:
                await create_all_objects(running_app, app._local_state, context)
                receipt = capture.require(
                    app_id=running_app.app_id,
                    function_id=worker.object_id,
                    image_id=image_ids[0],
                )
        assert client.stub is transport
        assert worker.is_hydrated
        assert list(running_app.function_ids.values()) == ["fu-fresh"]
        assert [name for name, _ in calls] == ["precreate", "create"]
        assert receipt.precreate_request_bytes == calls[0][1]
        assert receipt.request_bytes == calls[1][1]
        precreated = pb.FunctionPrecreateResponse.FromString(receipt.precreate_response_bytes)
        created = pb.FunctionCreateResponse.FromString(receipt.response_bytes)
        assert precreated.function_id == created.function_id == worker.object_id
        assert created.function.SerializeToString(deterministic=True) == receipt.definition_bytes

    asyncio.run(exercise())
