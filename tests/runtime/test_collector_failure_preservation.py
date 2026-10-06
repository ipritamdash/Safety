"""Collector failures retain their identity even when the evidence sink also fails."""

import pytest

from specdec_robustness.diagnostic import collect_diagnostic_phase
from specdec_robustness.engines.sglang_native import NativeGreedyRequest, NativeProtocolError
from specdec_robustness.prototype import collect_phase


@pytest.mark.parametrize("collector", ["prototype", "diagnostic"])
def test_original_protocol_failure_survives_failed_failure_record(collector):
    primary = NativeProtocolError("invalid native body", raw_response={"incomplete": True})
    records = []

    class Logger:
        def log(self, record):
            records.append(record)
            if record["record_type"].endswith("failed"):
                raise OSError("evidence disk full")

    def generate(*args):
        raise primary

    request = NativeGreedyRequest("fixture", (1, 2), 8, 42)
    with pytest.raises(NativeProtocolError) as caught:
        if collector == "prototype":
            collect_phase(
                [request], generate, Logger(), phase="target-before", work_request_ids={"fixture"}
            )
        else:
            collect_diagnostic_phase(request, generate, Logger(), phase="target-before")
    assert caught.value is primary
    assert records[-1]["raw_response"] == {"incomplete": True}
    assert any("evidence disk full" in note for note in primary.__notes__)
