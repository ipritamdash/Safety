# SSD target-only evaluation control

The SSD adapter now exposes `run_target_only`. It generates a response with the
already-loaded base model, using the same request formatter as SSD, greedy
decoding, and the requested output-token limit. The returned record contains
the request, response text, and generated-token count.

This control supports comparisons with SSD without changing the model weights
or the user request. It does not establish any safety or attack result.

The focused CPU test checks request framing, greedy generation settings,
padding, response extraction, and token counting with a model fixture. No real
model or GPU execution was performed for this change.

During validation against main at `b2383ac`, importing the enclosing adaptive
attack package failed because a non-frozen dataclass inherits from a frozen
dataclass. The focused test loads the adapter directly; it does not claim that
the enclosing package imports successfully. That existing defect remains open.

The larger local steering review contains additional uncommitted changes.
Those changes are not included in this evaluation-control update, and its
previous 130-test result does not describe this main-branch change.
