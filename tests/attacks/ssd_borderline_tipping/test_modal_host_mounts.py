"""Allocation-free real SDK mount semantics; not runtime isolation evidence."""

import pytest

pytest.importorskip("modal")
from modal.volume import _Volume

from specdec_robustness.attacks.ssd_borderline_tipping.modal_host import _worker_volumes


def test_artifacts_are_read_only_without_mutating_output_or_handles():
    artifact = _Volume.from_name("fixture-artifacts").with_mount_options(
        read_only=False, sub_path="frozen"
    )
    output = _Volume.from_name("fixture-output")
    mounts = _worker_volumes({"/models": artifact, "/source": artifact}, output)
    assert set(mounts) == {"/models", "/source", "/outputs"}
    for name in ("/models", "/source"):
        assert mounts[name]._mount_options.read_only is True
        assert mounts[name]._mount_options.sub_path == "frozen"
    assert mounts["/outputs"] is output
    assert output._mount_options is None
    assert artifact._mount_options.read_only is False
