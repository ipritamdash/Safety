# Runtime audit, 2026-10-05

This is an independent audit of the native HTTP clients and the task and measurement runtimes on branch `claude/admiring-wright-2wo8b1`, starting from HEAD `73e732c`. **No runtime, evidence, reporting, launcher, probe, panel, source pin, config, fixture or existing test file was changed.** The audit added only this document and two new test files:

- `tests/test_audit_runtime_http.py`
- `tests/test_audit_runtime_evidence.py`

No GPU, Modal or network call was made. The test servers bind only to 127.0.0.1.

Each defect below has a reproducing test marked `xfail(strict=True, reason="AUDIT-RT-n: ...")`. Each of those tests asserts the correct behaviour, so it fails on the current code. Once the defect is fixed the test XPASSes, which strict mode reports as a failure. The marker must then be removed.

To avoid reporting known issues twice, I read the last 40 commits first. The following were already fixed and are not re-reported:

- the body deadline (4b90a07)
- the header-phase deadline for the two native clients (1930714)
- the structured body deadline and partial bodies (3387b61)
- primary-error preservation (fbe02bd, f86839c, 84921a3)

One issue is known and still unfixed: `modal_sampling_replay.stop_group` waits only for the group leader. It is also not re-reported.

## Scope

| File | Coverage |
|---|---|
| `src/specdec_robustness/engines/sglang_native.py` | Fully read and exercised over loopback |
| `src/specdec_robustness/task_prototype.py` | Fully read and exercised over loopback |
| `scripts/modal_task_prototype.py` | Fully read (capture, run_phase, run_remote, verify_tokenizer, audit_native_sources, restore_candidates, launcher) |
| `scripts/structured_prompt_measurement.py` | capture, read_body, confirm_startup_gc, write and run fully read; schedule/contrast code skimmed |
| `scripts/original_task_prototype.py` | capture_attempt, run_phase and run fully read; audit_original/summarize not inspected |
| `scripts/modal_sampling_replay.py` | Only the helpers used above (write_json, safe_file, git_blob, stop_group, wait_ready, remaining, restore_sources, apply_candidates, server_command, audit_server) |
| `scripts/modal_structured_prompt_measurement.py` | Only the finally/commit path (lines ~280-325) |
| `src/specdec_robustness/target_constructor_patch.py` | Skimmed (apply/rollback self-verification) |
| `original_verifier_model_probe.py`, observers, `prototype.py` | Only collect_phase's except clause; the rest not inspected |

## Findings

All file:line references are to HEAD `73e732c`.

| ID | Severity | Location | Test |
|---|---|---|---|
| AUDIT-RT-1 | Low | `sglang_native.py:245` | `test_audit_runtime_http.py::test_native_client_does_not_follow_a_redirect`, `::test_task_client_does_not_follow_a_redirect` |
| AUDIT-RT-2 | Low (environment-dependent) | `sglang_native.py:245` | `test_audit_runtime_http.py::test_native_client_ignores_environment_proxy` |
| AUDIT-RT-3 | Low | `sglang_native.py:425` | `test_audit_runtime_http.py::test_native_malformed_status_line_is_a_transport_failure` |
| AUDIT-RT-4 | Low-medium | `structured_prompt_measurement.py:25, 564` | `test_audit_runtime_evidence.py::test_structured_capture_header_phase_is_bounded_by_the_deadline` |
| AUDIT-RT-5 | Low-medium | `structured_prompt_measurement.py:587` | `test_audit_runtime_evidence.py::test_structured_raw_body_never_overwrites_existing_evidence`, `::test_structured_raw_body_is_fsynced_before_parsing` |
| AUDIT-RT-6 | Low | `modal_task_prototype.py:440-441` via `modal_sampling_replay.py:133-136` | `test_audit_runtime_evidence.py::test_task_status_write_failure_keeps_previous_status` |
| AUDIT-RT-7 | Medium (impact unverified) | `structured_prompt_measurement.py:607-623`; `sglang_native.py:324-329` | `test_audit_runtime_evidence.py::test_structured_stop_must_end_on_a_pinned_eos` |

### AUDIT-RT-1: redirects are followed silently and turn the POST into a body-less GET

**Observed.** `urlopen` builds its opener with the default `HTTPRedirectHandler`. If `/generate` answers `302 Location: <url>`, both clients send a fresh GET with no payload to `<url>`. They then capture and parse that reply as if it were the `/generate` observation. The test server saw `GET /generate`, and the client returned a valid observation.

The redirected connection does keep the original total deadline; this was verified separately. A redirect to an `https://` URL would leave the deadline-bounded handler, but that variant was not tested.

**Expected.** Any 3xx is a transport failure carrying `http_status=302` and the redirect bytes.

**Suggested fix.** Build the opener without redirect handling, either with a `HTTPRedirectHandler` subclass whose `redirect_request` returns `None` or by raising on any 3xx.

**Owner.** Claude implementation session (`sglang_native.py`).

**Practical risk.** Low. Pinned SGLang does not redirect `/generate`.

### AUDIT-RT-2: proxy environment variables reroute loopback requests

**Observed.** `build_opener` installs `ProxyHandler`, which reads `http_proxy` from the environment. If `http_proxy` is set and `no_proxy` is unset, the request for `http://127.0.0.1:<port>/generate` goes to the proxy, and the proxy's 502 becomes the observation. The total deadline still applies. Whether Modal containers set `http_proxy` is **unverified**. This sandbox sets only `https_proxy`/`no_proxy`, so current loopback runs here are unaffected.

**Expected.** The pinned endpoint is contacted directly.

**Suggested fix.** Pass `ProxyHandler({})` to `build_opener`.

**Owner.** Claude implementation session.

### AUDIT-RT-3: a malformed status line bypasses NativeTransportError and the capture hook

**Observed.** A peer that sends `NOT-HTTP garbage` makes `SGLangNativeClient.generate` raise a raw `http.client.BadStatusLine`. That exception is an `HTTPException`, not an `OSError`, so the `except (OSError, IncompleteRead)` handler does not catch it. `capture_response` is never called, and the docstring claim "Transport failures raise NativeTransportError" does not hold. `LineTooLong` and "too many headers" follow the same path; this was reasoned from the code, not tested separately.

`prototype.collect_phase` still records a generic failure. `NativeTaskClient` intentionally lets header-phase errors escape raw (see the existing `test_task_trickling_headers_are_bounded_by_the_total_timeout`), so that client is not flagged.

**Expected.** `NativeTransportError` with `http_status=None`, and the hook invoked once.

**Suggested fix.** Catch `http.client.HTTPException` together with `OSError`.

**Owner.** Claude implementation session.

### AUDIT-RT-4: structured measurement headers are not bounded by the shared deadline

**Observed.** `structured_prompt_measurement.py` imports the stdlib `urllib.request.urlopen` (line 25), not the deadline-bounded `sglang_native.urlopen`. Commit 1930714 fixed only the two native clients. With a peer that trickles one header byte every 0.1 s, `capture()` ran 4.01 s against a 0.6 s deadline and ended only when the peer closed. The raw archive was still written.

The same stdlib pattern appears at `confirm_startup_gc` (line 485) and the server_info read (line 1010). That was found by inspection and not tested separately.

**Why it matters.** The launcher commits the volume only in its `finally` block (`modal_structured_prompt_measurement.py` ~line 322). An overrun that reaches the 900 s platform kill would skip that commit.

**Expected.** The header phase ends within the deadline.

**Suggested fix.** Use `sglang_native.urlopen` in all three call sites.

**Owner.** Claude implementation session. This applies to new runs only; the already-submitted B run is frozen.

### AUDIT-RT-5: structured raw bodies are neither exclusive nor fsynced

**Observed.** `archive()` writes `<rid>.body` with `Path.write_bytes`. This silently replaces an existing file: the test's pre-existing "earlier evidence" was overwritten. It also never calls `fsync`; the recorded fsync set was empty.

By contrast, the task runtimes (`modal_task_prototype.capture` and `original_task_prototype.capture`) use `open("xb")`, `fsync` and `storage.commit()` before parsing.

The structured archive does happen before parsing and scoring, so an ordinary parse or score failure does not lose bytes. Normal runs use fresh directories, so the overwrite is defensive rather than observed in practice.

**Expected.** An exclusive create and an fsync before parsing.

**Suggested fix.** Mirror the task runtime's capture.

**Owner.** Claude implementation session.

### AUDIT-RT-6: a failed status write destroys the previous status.json

**Observed.** `persist_status` calls `base.write_json(..., exclusive=False)`, which opens with `"w"`, truncating the file before serialising. A write that fails part-way left `{"status": "failed", "late": ` in place of the earlier valid status. A container kill mid-write would do the same. This also applies to `original_task_prototype`, which uses `old.persist_status`. The helper is pinned by `BASE_SHA256`.

**Expected.** The previous status survives a failed write.

**Suggested fix.** In `persist_status` itself, without touching the pinned helper: write to a temporary file, fsync it, then `os.replace` it over status.json.

**Owner.** Claude implementation session.

### AUDIT-RT-7: structured completion status is not bound to the pinned EOS IDs

**Observed.** For a stop, `parse_native_observation` checks only `finish_reason.type`. It does not require `matched == output_ids[-1]` or that the matched ID is one of the pinned EOS IDs (248046, 248044). `structured_prompt_measurement.capture` adds no such check. A response that stops on token 4242 is accepted as `completed=True` and scored.

The task runtime rejects the same response (`task_prototype.py:263-266` and `modal_task_prototype.py:518-522`), so the two runtimes disagree on EOS handling.

The real-world impact is **unverified**: if the server only ever stops on 248046/248044, no recorded row is affected.

**Expected.** A stop on anything other than a pinned EOS ID equal to the final output ID fails after archiving.

**Suggested fix.** Add the task runtime's check in `capture()`. This changes completion and scoring semantics, so it is an eval change and needs its own commit.

**Owner.** Claude implementation session, with methodology review.

## Verified-correct behaviour (passing tests)

- **Redirect deadline.** A redirected connection shares the original deadline; it gets no fresh budget.
- **Chunked transfer encoding**, for both clients:
  - complete bodies are reassembled and captured exactly;
  - trickling chunked bodies stop within the deadline, keeping their bytes;
  - truncated chunked bodies fail with the 31 received bytes captured.
- **No keep-alive.** Requests carry `Connection: close`.
- **Latency intervals.** `latency_s` and `client_wall_s` exclude the capture hook: a 0.4 s hook delay was not counted. Both intervals cover dispatch through the full body read.
- **EOS constants agree** across:
  - `modal_task_prototype.EOS_IDS`
  - `task_prototype.PINNED_EOS_TOKEN_IDS`
  - the `NativeTaskRequest` default
  - `plan()["generation_eos_token_ids"]`

  The task parser rejects a non-EOS stop and accepts 248044.
- **Source audit.** `audit_native_sources` rejects a modified source and a symlink escaping the package. This was tested with substituted pins.
- **Tokenizer verification.** `verify_tokenizer` rejects each of the following, and accepts the matched case:
  - a generation-config EOS mismatch;
  - an asset hash mismatch;
  - a rendered-template mismatch;
  - an input-ID mismatch.

  Caveat: `tokenizers`, `jinja2` and `huggingface_hub` are not installed locally, so this test uses stub modules. It checks the decision logic, not the real tokenizer or template.
- **By inspection, not by new tests:**
  - every server process is stopped via `stop_group` in a `finally` block in all three runtimes;
  - patches are restored and re-audited in `finally` blocks;
  - status is persisted on every failure path that reaches the `finally` blocks;
  - existing tests cover task-runtime raw-body durability before parsing.

## Hypotheses not reproduced

- **Connect overrun on multi-address hosts.** `socket.create_connection` gives each resolved address the full remaining time, so a hostname with N unreachable addresses could overrun the deadline up to N times. Current endpoints are the IP literal 127.0.0.1 (N=1), and this was not reproduced.
- **https:// and DNS.** These are documented as unbounded in `urlopen` and the client docstrings. The documentation is honest; no test was run because no TLS server was available.
- **Structured `write()`.** It truncates before writing, but `json.dumps` runs first, so a serialisation error cannot destroy the file. Only a crash mid-write could, and that was not reproduced.
- **server_info reads in `modal_task_prototype` and `original_task_prototype`.** These use the stdlib `urlopen` and `reply.read()`, so trickling is bounded per operation only. A non-200 reply raises HTTPError before its body is written, and the body file is neither fsynced nor exclusive. This was found by inspection only and has low impact.
- **Status-line and header bytes are not kept on header-phase failures.** The "every byte received" claims refer to body bytes. This is a wording precision issue, not a demonstrated loss of body evidence.
- **Final source audit scope in the original task runtime.** The final audit covers the 16 pinned blobs, not `dspark_accept.py`. That file relies on `rollback_target_constructor`'s own hash verification, which looked sound on a skim.

## Unresolved items and next action

1. **RT-7 impact (CPU only, no spend).** Check the archived structured-run raw bodies (`*.body`) for any `finish_reason.matched` outside {248046, 248044}. A clean result bounds RT-7 to future runs.
2. **Modal behaviour.** It is unverified whether Modal containers set `http_proxy` (RT-2), and whether uncommitted volume writes survive a platform kill (RT-4/RT-5).
3. **Fix order.** The implementation session should fix RT-4, RT-5 and RT-7 before the next structured or EAGLE3 measurement run, and RT-1 to RT-3 and RT-6 together in `sglang_native.py` and `persist_status`. Each fix will flip its xfail test to XPASS, after which the marker is removed.
