# RunningHub registry (vendored)

Source: <https://github.com/HM-RunningHub/ComfyUI_RH_OpenAPI/tree/main/developer-kit>

| File | Version / date | SHA-256 |
|---|---|---|
| `model-registry.public.json` | `public-2026-04-29` (546 models) | `6b8167e6f33a4fdedc18d7fa290f95a1f4b2501d0c842c800b720e9165f95f84` |
| `pricing.public.json` | pricing entries updated 2026-11-10 | `b9da83f95a5b02942917dc7b6c0fceb9e3fe0d096bacf03c62a9119660dd1be0` |

These files are the schema source of truth for the standard-model client in
`nru/teacher/`. Do not invent endpoint paths, parameter names or enum values.
If an endpoint is not in the registry, ask for its official schema instead of
guessing.

## Updating

```bash
curl -sSL -o configs/runninghub/model-registry.public.json \
  https://raw.githubusercontent.com/HM-RunningHub/ComfyUI_RH_OpenAPI/main/developer-kit/model-registry.public.json
curl -sSL -o configs/runninghub/pricing.public.json \
  https://raw.githubusercontent.com/HM-RunningHub/ComfyUI_RH_OpenAPI/main/developer-kit/pricing.public.json
python - <<'PY'
import hashlib, pathlib
for p in ['configs/runninghub/model-registry.public.json', 'configs/runninghub/pricing.public.json']:
    print(p, hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())
PY
```

Record the new version and hashes here.

## Key type note

The standard-model endpoints under `/openapi/v2/{endpoint}` require an
**Enterprise-Shared** API key. A consumer (`NORMAL`) key returns error `1014`.
The consumer-key path used for B1/B2 is the AI App / ComfyUI workflow API; see
`tools/runninghub/README.md`.
