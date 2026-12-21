---
name: numerai-model-upload
description: Export a Numerai Classic model as a self-contained predict function, test the pickle in a fresh matching environment, upload through Numerai MCP and debug validation failures.
---

# Numerai model upload

Classic (tournament 8) accepts model uploads. During onboarding, use only `.onboarding/` at the root of the `example-scripts` clone. Keep the caller's model ID, environment and hosted filenames. Let `numerai-onboarding` handle progress, recovery and status polling. Otherwise use the caller's workspace. Stop after the requested operation. Export or validation alone needs no upload destination.

## Match the runtime

**Requirements** — Numerai MCP and HTTPS for hosted operations. Use macOS or Linux, the hosted Python and locked PyArrow for the downloader and validator. Validation also needs the locked numpy, pandas, cloudpickle and model dependencies.

Call `get_model_environment` for the hosted image, `pythonVersion`, `poetryLockUrl`, `dataVersion` and `files`. If the tools or permissions are missing, point to the [installer](../../../README.md#using-agents), ask the user to restart their agent and stop. Never read or print a key.

Verify the Python major and minor version and the installed packages against the image's tagged lock. During onboarding, reuse the verified environment. Repeat the [environment check](../numerai-onboarding/SKILL.md) if it changes. Any matching environment works. Use only locked dependencies for inference. For a research model, strip a leading `v` from the recorded training version and compare with `dataVersion` before export. Tell the user about mismatches and resolve compatibility first. Onboarding uses the hosted default throughout.

## Export

Set `skill` to the absolute directory containing **this** `SKILL.md`, `python` to the matching interpreter and `workspace` to the chosen workspace. Use absolute paths.

**Bundled walk-forward model** — Use the trainer's returned `checkpoint` and the [exporter](scripts/export_walk_forward.py). The exporter omits the local source directory from the file. Use the returned `model` path. Do not generate export code.

```sh
"$python" -IB "$skill/scripts/export_walk_forward.py" "$checkpoint" "$workspace/model.pkl" --json
```

**Custom models only** — Preserve the trained model, preprocessing and ordered feature names. Build one self-contained callable with this signature.

```python
def predict(live_features: pd.DataFrame, live_benchmark_models: pd.DataFrame) -> pd.DataFrame:
    ...
```

- Include the trained CPU model, ordered feature list and preprocessing inside the pickle. Select columns by name in training order. Never depend on training files, credentials or repository imports at inference time.
- Use the live index. If using benchmark predictions, align them to the same rows before combining them. Use the stock and date keys if needed.
- Return a DataFrame with exactly one column, `prediction`, and one finite value in [0, 1] per input row. Preserve the input index and order. For a single live date, percentile ranks via `rank(pct=True)` work.
- Serialize the function with `cloudpickle`. If it uses code from your own module, package that code by value. Write a temporary file and atomically rename it to a `.pkl` in the workspace.

## Test locally before any upload

Set `live_name` and `benchmark_name` to the exact hosted `files.live` and `files.liveBenchmarkModels`.

1. Prepare the downloader command first. Request each link once. If your client supports tool calls in code, fetch the links and pass both strings directly from MCP to the quoted heredoc in the same block. For each filename use MCP `graphql_query` with `query($f: String!) { dataset(filename: $f) }` and the exact filename as variable `f`. Replace the two placeholder lines with the intact returned URLs. Run the [live downloader](scripts/download_live.py) in a fresh directory. Keep the delimiter quoted and unindented. Keep links out of chat, files and logs.

   ```sh
   inputs=$(mktemp -d "${workspace:?}/live.XXXXXXXX") &&
   "$python" -IB "$skill/scripts/download_live.py" --output-dir "$inputs" \
     --live "$live_name" --benchmarks "$benchmark_name" --json <<'DATASETS'
   LIVE_URL
   BENCHMARKS_URL
   DATASETS
   ```

2. Keep successful paths from `files`. Request fresh links through MCP only for `renew` entries. For `retry`, check connectivity and reuse the URL. For `failed`, fix the cause. Retry in the same directory with only the missing filename flags and URL lines.
3. Require both downloads from this pair. Set `live` and `benchmarks` to the returned `files.live` and `files.liveBenchmarkModels` paths. Set `model` to the trusted pickle’s absolute path. Loading a pickle executes code. Run the [validator](scripts/validate_export.py).

   ```sh
   "$python" -IB "$skill/scripts/validate_export.py" "$model" "$live" "$benchmarks" --json
   ```

4. Require exit 0 and `ok: true`. A fresh process checks one or two positional parameters and the output contract above. Keep the returned `sha256` as `digest`. The JSON also reports predictions, seconds and peak MB. Stay under 600 seconds and 4000 MB. Aim for less than half of each. See stderr and `--help` for failures and exit codes.
5. If validation fails, fix the cause, export again and repeat the test. Never report success, request authorization or upload an untested or failed file. Give the caller the tested path and result.

## Upload the tested file

Use the [uploader](scripts/upload_pickle.py) with the tested file and validator's digest. Have the command ready before requesting authorization.

If setup returned `reporting: "helpers"`, the local validator reports export success. Do not send a duplicate report. Follow the onboarding skill for missing steps.

During onboarding, **reread `get_onboarding_status` immediately before each `get_upload_auth`**. Require the same open `startedAt` and `model.id` with `prepare_upload`. For a retry require `retry_upload` and the same failed `hosted.pickleId` instead. If anything changed, follow the latest `nextStep` without uploading.

Outside onboarding, ask which model to use. List models with `graphql_query` and `query { account { models { id name } } }` if needed. Only create a new Classic model with the user's agreement. A submission webhook must be off. Never change an existing model's settings without permission.

1. Request authorization once per transfer. Call `upload_model` with the linked model ID and the default filename.

   ```json
   {"operation": "get_upload_auth", "modelId": "<model.id>", "filename": "model.pkl"}
   ```

   Numerai adds a unique suffix to the filename. Keep the local path in `$model` for the uploader below. A path in `filename` will fail. For a custom upload name outside onboarding, use a plain `.pkl` filename that starts with a letter or digit and contains only letters, digits, dashes or underscores before the extension.

   Pass this response’s `computePickleUploadAuth.url` directly to the uploader. If your client supports tool calls in code, request authorization and pass the returned URL to the quoted heredoc in the same block.

2. Immediately replace the entire `SIGNED_UPLOAD_URL` line below with the exact URL. Keep the delimiter quoted and the closing line unindented. This passes the URL on stdin without shell expansion. The short-lived link can appear in the command, approval and tool history. Never put it in messages, saved files, logs, reports or uploader arguments. Never use this method for API keys.

   ```sh
   "$python" -IB "$skill/scripts/upload_pickle.py" "$model" --sha256 "$digest" --json <<'NUMERAI_UPLOAD'
   SIGNED_UPLOAD_URL
   NUMERAI_UPLOAD
   ```

   Continue only on exit 0 (`uploaded`). On exit 3 recheck status and renew the expired authorization. On exit 4 check status before any retry. For other errors fix the cause and revalidate a changed file.
3. Read `filename` from the successful `upload_pickle.py` JSON result. If it is missing, stop. Never substitute the local filename or one from an authorization response. Call `upload_model` with `operation: "create"`, the same `modelId` and that uploader `filename`. Omit `dockerImageId` and `dataVersionId` to use the verified defaults. Registration also assigns the upload.

On unverified email, ask the user to verify it on [numer.ai](https://numer.ai) and stop. For round opening, validation in progress or a temporary limit, wait a few minutes and recheck status. If registration was rejected temporarily after a successful PUT, retry only registration with the same returned filename. If the outcome is uncertain, check `operation: "list"` for that model and filename and, during onboarding, reread status first. Never repeat a successful registration. Stop if the outcome is still unclear.

## Follow validation

During onboarding return to `get_onboarding_status` and follow `nextStep`. Only say this upload is scheduled if `hosted.liveScheduled` is true. Otherwise, for standalone uploads, poll `upload_model` with `operation: "list"` for the upload about once a minute. Validation usually takes 5 to 10 minutes. Diagnostics run automatically and usually take 10 to 20 minutes. Never call `run_diagnostics`.

If validation fails, list the exact `pickleId`, find its failed trigger and request `operation: "get_logs"` with that `pickleId` and `triggerId`. Check the environment for binary errors, remove local imports, verify live columns and output alignment, or reduce size for resource errors. Fix, re-export, repeat the local test and upload again to the same model.
