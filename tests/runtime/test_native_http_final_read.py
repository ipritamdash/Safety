"""A completed body cannot bypass the total deadline after its final read."""

import pytest

from specdec_robustness.engines import sglang_native


@pytest.mark.parametrize("body", [b"complete body", b""])
@pytest.mark.parametrize("finished", [0.5, 1.0, 2.0])
def test_final_read_checks_deadline_and_retains_received_bytes(monkeypatch, body, finished):
    now = [0.0]
    monkeypatch.setattr(sglang_native.time, "monotonic", lambda: now[0])

    class Response:
        done = False

        def isclosed(self):
            return self.done

        def read1(self, size):
            self.done = True
            now[0] = finished
            return body

    chunks = []
    if finished >= 1.0:
        with pytest.raises(TimeoutError, match="total timeout"):
            sglang_native.read_http_body(Response(), chunks, deadline=1.0)
    else:
        sglang_native.read_http_body(Response(), chunks, deadline=1.0)
    assert chunks == ([body] if body else [])
