# nru.teacher

Contract-following client for RunningHub **standard model APIs** (`/openapi/v2`).

## Key type

These endpoints require an **Enterprise-Shared** API key. A consumer
(`NORMAL`) key returns error `1014`; that is expected, not a bug in this client.

For the consumer-key B1/B2 path (AI App / custom ComfyUI workflow), use
`tools/runninghub/` instead.

## Usage

```bash
.venv/Scripts/python.exe -m nru.teacher check
```

The key is read from:

1. `RUNNINGHUB_API_KEY`
2. `configs/runninghub.local.json` (gitignored)

The base URL defaults to `https://www.runninghub.cn/openapi/v2`. This project's
consumer key is registered on the international site, so the local config uses
`https://www.runninghub.ai/openapi/v2`.

## Schema

`configs/runninghub/model-registry.public.json` is the single source of truth
for endpoint names, parameter names, types and enum values. Unknown fields are
rejected rather than silently dropped.

## Tests

```bash
.venv/Scripts/python.exe -m pytest tests/test_runninghub_client.py -q
```

The client implements upload → submit → poll → download, terminal status
handling, timeouts, retry-only-transient errors, sanitized logging, and a
JSONL task manifest.
