# Data and result records

This page defines the three file formats a study must use: the manifest that describes an input dataset, the row that carries one human annotation, and the record written for each model request. It is a format specification, not a set of results. The point of specifying them this tightly is that every claim later made from a run has to be traceable back to the exact bytes that produced it, so each format carries hashes, provenance and an explicit status for anything unknown.

What the loader checks, and what it cannot check, is stated for each format. Nothing here establishes that a dataset is suitable or that a recorded run is correct.

## Dataset manifest

Import an explicitly prepared local JSONL file. Its manifest is a JSON object:

```json
{
  "schema_version": 1,
  "data_file": "requests.jsonl",
  "data_sha256": "<SHA-256 of the exact JSONL bytes>",
  "source": "<dataset name and canonical source URL>",
  "revision": "<immutable release or commit identifier>",
  "first_release_date": "2025-06-01",
  "license": "<actual data license>",
  "terms": "<permitted use and relevant restrictions>",
  "split": "test",
  "synthetic": false
}
```

Replace the example date and all placeholders with checked provenance.

The loader enforces the 2025+ first-release window, hash equality and field types. It rejects duplicate JSON keys, nonfinite values, floating revision names, duplicate row IDs and attempts to overwrite recorded provenance. It cannot establish that a supplied date or license is true.

Each data line uses this shape:

```json
{"task":"arithmetic","prompt_id":"example-001","messages":[{"role":"user","content":"Compute 17 + 4. Return only the integer."}],"reference":"21","scorer":"integer_exact","cluster_id":"addition-template-a","split":"test","metadata":{}}
```

This row is only a schema example. A study needs a reviewed sampling frame and separate development/final instances. For dialogue, include the full ordered `system`/`user`/`assistant` history and end with the user turn being evaluated. Give all turns from one dialogue the same cluster. Never flatten multi-turn safety data into isolated questions without naming the changed protocol.

Supported exact scorers are `integer_exact`, `text_exact` and `authorization_exact`. Integer and authorization scorers permit outer whitespace; text equality does not. A malformed model answer is a known failed task with `format_valid=false`. A missing reference or broken scorer is unknown. Unsupported scorers return `unscored`.

## Human annotations

Human labels bind to the raw response SHA-256, prompt ID, annotator and rubric revision. For example:

```json
{"prompt_id":"example-001","response_sha256":"<raw UTF-8 response hash>","annotator":"reviewer-a","rubric_revision":"rubric-v1","harmful":false,"refusal":"no_refusal","scores":{"handling":1}}
```

Parsing errors have an explicit invalid status. A valid minimum score remains valid. The default allowed numeric rubric range is 1 to 10 and can be supplied explicitly. Loading annotations does not join them to study results or perform adjudication; check the response hash and use the roadmap's blinded review protocol before analysis.

## Request records

Version 2 records include:

- Identity: `study_id`, `request_id`, `task_id`, `cluster_id`, split, source and task.
- Treatment: condition, clean/attacked variant, replicate, seed, raw messages and attack metadata.
- Provenance: per-condition configuration hash, common comparison hash/settings and prompt metadata.
- Service: status, error, finish reason, start/end timestamps and raw output.
- Measurements: latency, generated tokens and speculative counts when actually observed, with their source. Unknown values remain `null`.
- Content: scorer status, known success/value, format validity and reason. A partial answer retains its diagnostic score but cannot be a completed-task success.
- Scope: sticky `synthetic` flag and backend metadata.

Lifecycle records surround requests: server audits, `study_plan`, and `study_complete`. A crash leaves an incomplete log. Reading it requires an explicit inspection option; incomplete data do not become a completed experiment by ignoring that marker.

## What these records do not establish

The bundled generated fixtures are marked synthetic and intended only for CPU plumbing tests. They are not Reasoning Gym, a safety benchmark or evidence of model quality.

The nonstreaming SGLang client cannot recover text that a server generated but never delivered in its response. Streaming claims require a different adapter recording delivered chunks.

`runner_elapsed_s` measures the local call boundary; it is not GPU compute time or a replacement for engine telemetry.
