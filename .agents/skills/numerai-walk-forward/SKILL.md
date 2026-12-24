---
name: numerai-walk-forward
description: Train a first Numerai Classic model quickly. Stream selected training columns, score unseen dates, resume interrupted training and leave the model ready for export. Use during onboarding or on its own.
---

# Walk-forward training

Tell the user you will test the model on later dates before it learns from them. Run the [bundled trainer](scripts/train.py) directly. Do not generate a replacement trainer. The onboarding skill handles setup and progress. The upload skill handles export and upload.

## Run or resume

Use the Python major/minor and tagged Poetry lock from `get_model_environment`. The trainer requires Python 3.11+, LightGBM, NumPy, pandas and PyArrow. Missing data requires Numerai MCP and HTTPS. A complete cache works offline.

**During onboarding**, a missing `.onboarding/` is a normal first run. Setup creates it. If setup has not passed in this checkout, run this command now from the clone root, even if the server already records `env.ready`. Substitute `pythonVersion` and `poetryLockUrl` from `get_model_environment` and the linked `attemptRef` from status. Omit `--attempt-ref` if absent.

Request download permission on the first setup call in a restricted sandbox. In Codex the shell call itself requests permission. Set `sandbox_permissions="require_escalated"` and supply a short `justification` for downloading the lockfile and packages. Respect a denial.

```sh
python3 -IB .agents/skills/numerai-onboarding/scripts/prepare_environment.py --python 'PYTHON_VERSION' --lock-url 'POETRY_LOCK_URL' --attempt-ref 'ATTEMPT_REF' --json
```

Wait for exit 0, `ok: true` and `model_reloaded: true`. Use the returned `executable` as `python` and this clone's `.onboarding/` as the workspace. Follow [onboarding step 3](../numerai-onboarding/SKILL.md) for progress reporting, then continue directly to step 1 below in the same turn.

For standalone training agree on a workspace with the user and use the matching interpreter. In either flow, set `skill` to the absolute directory containing **this** `SKILL.md` and `workspace` to the absolute workspace path. Set `version`, `features` and `train` to the exact hosted `dataVersion`, `files.features` and `files.train` values.

1. If the workspace has no `walk-forward/` directory, request both links from MCP now, starting with features. This applies even when the account has an open attempt. Otherwise, run the trainer without URLs first. A complete cache works offline.

   ```sh
   "$python" -IB "$skill/scripts/train.py" --workspace "$workspace" \
     --version "$version" --features "$features" --train "$train" --json
   ```

   Exit 3 means to request the named inputs **in this turn**. Map `features` to `files.features` and `train` to `files.train`. For `features,train` request both, starting with features. For a single missing input request only that file.

   Prepare the trainer command before requesting links. Request each link once, with no preliminary lookup. If the client supports tool calls in code, request both links and start the trainer in one block. Insert the returned strings directly into the quoted heredoc. For each needed filename call MCP `graphql_query` with `query($f: String!) { dataset(filename: $f) }` and the exact filename as variable `f`. Replace the placeholder lines with the intact returned URLs, one per line. Omit unneeded lines. Keep the delimiter quoted and unindented. Keep links out of chat, files and logs.

   ```sh
   "$python" -IB "$skill/scripts/train.py" --workspace "$workspace" \
     --version "$version" --features "$features" --train "$train" --urls-stdin --json <<'DATASETS'
   FEATURES_URL
   TRAIN_URL
   DATASETS
   ```

2. Run one trainer per workspace. Watch only that task’s output. In Antigravity use `manage_task`. In Claude Code use the task ID and bounded output reads. Never start a separate monitor.

   - If setup returned `reporting: "helpers"`, the trainer sends both progress reports. Skip both MCP reports and keep the user updates. For manual onboarding, call `update_onboarding_status` with `{"reportStep":"data.ready"}` as soon as the trainer prints `data.ready` on stderr. This means the trainer can fit the first three batches together or resume a saved model. Skip the call if `stepsDone` includes it. If the signal and a count arrive together, report the signal before sharing the count. Keep event names and polling out of chat.
   - Share the first saved count from stderr. On a new download, explain that training starts as the data arrives. If a later count arrives near halfway, give one more update with the new count and what comes next. “Your model trained on [n] of [total] batches. I’ll share the local score next.” Use the actual counts. Give no other updates until the result unless the user needs to act. Wait for the same task to exit and read its JSON.

3. On exit 3 get fresh links through MCP only for the named files and resume. If a fresh link fails again, check access. On exit 4 check connectivity and retry with the same links. On exit 2 check arguments and input. On exit 1 resolve the training or cache error. Keep the last good checkpoint.
4. Require exit 0 and `verified_from`. If the result arrives with progress updates, skip the counts. Show the user the local score before the next tool call. Round the actual `score` to four significant digits for display and offer a breakdown by date. For manual onboarding, report `model.trained` after sharing the score. If `data.ready` arrived with the result, report it before `model.trained`. Skip steps already in `stepsDone`. Use the returned `checkpoint` for export. After the last batch, the trainer tests whether it can resume. Mention this automatic test only if it fails.

## What the trainer checks

- [Training data](scripts/training_data.py) uses the [range reader](scripts/parquet_ranges.py) for numeric small features, date and target. It verifies cached groups under `walk-forward/data/`, fetches missing ranges in the background and infers the target horizon from group 1 alone. If no single named target matches, it uses the longest known candidate horizon.
- The trainer fits groups 1–3 together with 300 trees. It scores labeled dates strictly beyond the previous fit date plus the horizon in Monday–Friday trading days, then adds 50 trees per group using the same parameters. Each score is the Pearson correlation of average prediction and target ranks for one date.
- After each fit it atomically updates `walk-forward/model/checkpoint.json`. It reopens the final model, replays from an earlier checkpoint offline in a separate directory, compares dated scores and final predictions and checks a second restart adds nothing. `verified_from` identifies the replay checkpoint. A verified, unchanged final checkpoint needs no more fitting.

The local score weights each valid date equally. Positive correlation means the model tended to rank better-performing stocks higher on unseen dates. For export, pass the checkpoint and matching environment to [the upload skill](../numerai-model-upload/SKILL.md).
