"""Real Modal protobufs, fake transport: no API calls or allocation."""

import asyncio
import hashlib

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.modal_capture import (
    capture_function_create,
)

modal = pytest.importorskip("modal")
_Client = pytest.importorskip("modal.client")._Client
pb = pytest.importorskip("modal_proto.api_pb2")


def pre_request():
    return pb.FunctionPrecreateRequest(app_id="ap-test", function_name="worker")


def request():
    return pb.FunctionCreateRequest(
        app_id="ap-test",
        existing_function_id="fu-test",
        function=pb.Function(
            function_name="worker",
            module_name="launcher",
            image_id="im-test",
            function_serialized=b"trusted code",
            definition_type=pb.Function.DEFINITION_TYPE_SERIALIZED,
        ),
    )


class Transport:
    def __init__(self):
        self.calls = 0
        self.pre_calls = 0
        self.pre_change = lambda response: None
        self.change = lambda response: None
        self.error = None
        self.other_rpc = object()

    async def FunctionPrecreate(self, req, **kwargs):
        self.pre_calls += 1
        result = pb.FunctionPrecreateResponse(function_id="fu-test")
        self.pre_change(result)
        return result

    async def FunctionCreate(self, req, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        result = pb.FunctionCreateResponse(
            function_id="fu-test",
            function=req.function,
            handle_metadata=pb.FunctionHandleMetadata(definition_id="de-test"),
        )
        self.change(result)
        return result


@pytest.fixture
def pair():
    # Constructing _Client does not open its channel. Only our fake stub is used.
    client = _Client("https://api.modal.com", pb.CLIENT_TYPE_CLIENT, None)
    transport = Transport()
    client._stub = transport
    return client, transport


def test_captures_complete_provider_bytes_and_restores(pair):
    client, transport = pair
    req = request()
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        assert client.stub.other_rpc is transport.other_rpc
        response = asyncio.run(client.stub.FunctionCreate(req))
        receipt = capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
        assert receipt.request_bytes == req.SerializeToString(deterministic=True)
        assert receipt.response_bytes == response.SerializeToString(deterministic=True)
        assert (
            receipt.function_definition_sha256
            == hashlib.sha256(response.function.SerializeToString(deterministic=True)).hexdigest()
        )
        response.function.image_id = "im-mutated"
        assert receipt.image_id == "im-test"
        with pytest.raises(ValueError, match="identity mismatch"):
            capture.require(app_id="ap-other", function_id="fu-test", image_id="im-test")
    assert client.stub is transport


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.ClearField("function"),
        lambda r: setattr(r, "function_id", ""),
        lambda r: r.handle_metadata.ClearField("definition_id"),
        lambda r: setattr(r.function, "image_id", "im-other"),
        lambda r: setattr(r.function, "function_serialized", b"different code"),
    ],
)
def test_incomplete_or_mismatching_response_blocks_receipt(pair, change):
    client, transport = pair
    transport.change = change
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        with pytest.raises(ValueError):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert client.stub is transport


def test_unrelated_function_does_not_satisfy_capture(pair):
    client, transport = pair
    req = request()
    req.function.function_name = "unrelated"
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        asyncio.run(client.stub.FunctionCreate(req))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
        asyncio.run(client.stub.FunctionCreate(request()))
        capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.calls == 2


def test_ambiguous_failure_never_retried_and_restores(pair):
    client, transport = pair
    transport.error = TimeoutError("ambiguous create")
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        with pytest.raises(TimeoutError):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="already attempted"):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.calls == 1
    assert client.stub is transport


def test_duplicate_success_invalidates_receipt(pair):
    client, transport = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="already attempted"):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.calls == 1


def test_rejects_function_data_before_rpc(pair):
    client, transport = pair
    req = pb.FunctionCreateRequest(
        app_id="ap-test",
        function_data=pb.FunctionData(function_name="worker", module_name="launcher"),
    )
    with (
        capture_function_create(client, function_name="worker", module_name="launcher"),
        pytest.raises(ValueError, match="single-definition"),
    ):
        asyncio.run(client.stub.FunctionCreate(req))
    assert transport.calls == 0


def test_version_and_nested_capture_guards(pair):
    client, _ = pair
    client.version = "1.5.2"
    with (
        pytest.raises(ValueError, match="exactly"),
        capture_function_create(client, function_name="worker", module_name="launcher"),
    ):
        pass
    client.version = "1.5.1"
    with (
        capture_function_create(client, function_name="worker", module_name="launcher"),
        pytest.raises(ValueError, match="nested"),
        capture_function_create(client, function_name="worker", module_name="launcher"),
    ):
        pass


def test_concurrent_duplicate_cannot_republish_receipt(pair):
    client, transport = pair

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        original = transport.FunctionCreate

        async def slow(req):
            entered.set()
            await release.wait()
            return await original(req)

        transport.FunctionCreate = slow
        with capture_function_create(
            client, function_name="worker", module_name="launcher"
        ) as capture:
            await client.stub.FunctionPrecreate(pre_request())
            first = asyncio.create_task(client.stub.FunctionCreate(request()))
            await entered.wait()
            with pytest.raises(ValueError, match="already attempted"):
                await client.stub.FunctionCreate(request())
            release.set()
            with pytest.raises(ValueError, match="invalidated"):
                await first
            with pytest.raises(ValueError, match="missing"):
                capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")

    asyncio.run(exercise())
    assert transport.calls == 1


def test_create_without_precreate_is_refused(pair):
    client, transport = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        with pytest.raises(ValueError, match="single-definition"):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.calls == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("app_id", "ap-other"),
        ("existing_function_id", "fu-other"),
        ("existing_function_id", ""),
        ("module_name", "other_module"),
    ],
)
def test_create_must_bind_exact_precreation(pair, field, value):
    client, transport = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        req = request()
        setattr(req.function if field == "module_name" else req, field, value)
        with pytest.raises(ValueError, match="single-definition"):
            asyncio.run(client.stub.FunctionCreate(req))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.calls == 0


def test_unrelated_precreation_does_not_authorize_create(pair):
    client, transport = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        req = pre_request()
        req.function_name = "other_worker"
        asyncio.run(client.stub.FunctionPrecreate(req))
        with pytest.raises(ValueError, match="single-definition"):
            asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.pre_calls == 1
    assert transport.calls == 0


def test_existing_precreation_is_not_a_fresh_lifecycle(pair):
    client, transport = pair
    req = pre_request()
    req.existing_function_id = "fu-prior-deployment"
    with (
        capture_function_create(client, function_name="worker", module_name="launcher"),
        pytest.raises(ValueError, match="fresh function precreation"),
    ):
        asyncio.run(client.stub.FunctionPrecreate(req))
    assert transport.pre_calls == 0


def test_returned_create_id_must_equal_precreated_id(pair):
    client, transport = pair
    transport.change = lambda response: setattr(response, "function_id", "fu-other")
    with (
        capture_function_create(client, function_name="worker", module_name="launcher"),
        pytest.raises(ValueError, match="identity"),
    ):
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        asyncio.run(client.stub.FunctionCreate(request()))


def test_duplicate_precreate_invalidates_completed_receipt(pair):
    client, transport = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        asyncio.run(client.stub.FunctionCreate(request()))
        with pytest.raises(ValueError, match="already attempted"):
            asyncio.run(client.stub.FunctionPrecreate(pre_request()))
        with pytest.raises(ValueError, match="missing"):
            capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
    assert transport.pre_calls == 1


def test_lifecycle_keeps_raw_precreate_evidence_detached(pair):
    client, _ = pair
    with capture_function_create(client, function_name="worker", module_name="launcher") as capture:
        req = pre_request()
        pre = asyncio.run(client.stub.FunctionPrecreate(req))
        expected_request = req.SerializeToString(deterministic=True)
        expected_response = pre.SerializeToString(deterministic=True)
        # runner.py takes this precreated ID into its tag_to_object_id mapping.
        create = request()
        create.existing_function_id = pre.function_id
        req.app_id, pre.function_id = "ap-mutated", "fu-mutated"
        asyncio.run(client.stub.FunctionCreate(create))
        receipt = capture.require(app_id="ap-test", function_id="fu-test", image_id="im-test")
        assert receipt.precreate_request_bytes == expected_request
        assert receipt.precreate_response_bytes == expected_response
