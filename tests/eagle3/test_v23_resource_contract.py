"""Check actual declaration arguments without creating a Modal app."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


def test_deployment_uses_declared_resource_ceiling(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "v23_resource_test", Path("scripts/modal_eagle3_native_prototype_v23.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    observed = {}

    class Image:
        def entrypoint(self, value):
            return self

        def env(self, value):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class App:
        def function(self, **kwargs):
            observed.update(kwargs)
            return lambda fn: fn

    sdk = SimpleNamespace(
        Image=SimpleNamespace(from_registry=lambda image: Image()),
        Volume=SimpleNamespace(from_name=lambda *args, **kwargs: object()),
        App=lambda name: App(),
    )
    monkeypatch.setattr(module, "serialized_worker", lambda: object())
    cache = SimpleNamespace(object_id=module.CACHE_ID, read_only=lambda: "readonly")
    module.declare(sdk, tmp_path, cache)
    assert observed["timeout"] == module.RESOURCES["platform_seconds"] == 12600
    assert observed["retries"] == 0
    assert observed["max_containers"] == 1
    assert observed["volumes"]["/models"] == "readonly"
    assert observed["cpu"] == (4, 4)
    assert observed["memory"] == (65536, 65536)
