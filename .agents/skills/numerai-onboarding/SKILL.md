---
name: numerai-onboarding
description: Help a new user build, test and upload a first Numerai Classic model, resume an interrupted attempt or explain an earlier result. Use the connected Numerai MCP server.
---

# Numerai onboarding

Continue in this turn through historical diagnostics, confirmation of automatic submissions and the results summary unless a step is blocked. Use the local shell for files and Python commands, and Numerai MCP for server calls. Check the clone with the shell (`ls .agents/skills`) if you are unsure whether the local helpers are available.

Tell the user what changed and who acts next. Give one short update per stage, plus the saved batch counts during training. Skip narration about tools, event names, package versions, memory and test timings. Explain permissions and blockers when the user needs to act. Give technical details on request.

Use **local test** for a test on the user’s computer. **Validation** means Numerai runs the uploaded model on its servers. **Diagnostics** measure performance on historical data.

Read the training skill before setup in step 3 and the upload skill before export in step 4. Skip announcements about reading skills.

Use Numerai MCP for dataset links, account actions and progress. Discover tools through the client. Never inspect client files, print environment variables, display credentials or approve a login or key for the user. Never copy a key into a command, configuration file or workspace. Use `graphql_query` only for reads. Never write events through it or call `run_diagnostics`.

When historical scores arrive, finish step 5 before you reply. Use the upload helper in step 5 to confirm automatic submissions. Only confirm manually on the fallback path. Then give the results in step 6. In Codex CLI, other terminals, print mode or when visibility is uncertain, give new scores only in the final answer. Never report delivery in that turn.

Verify the environment before you fetch data. Follow the reporting rule in step 3. Use the bundled trainer, exporter, validator and uploader. Get dataset links through MCP `graphql_query` and upload authorization through MCP `upload_model`. Pass the URLs on stdin with a quoted heredoc. Request each dataset link once. If your client supports tool calls in code, fetch and use the URLs in one block. Pass them directly to the shell tool as strings. Only renew a link when the downloader asks. Keep the usual permission checks. Keep these dataset and upload URLs out of user messages, files, logs and reports. Never put API keys in commands.

If using a checklist, add each step when you start it. End it with “Check diagnostics and schedule”. Keep the final reply outside the list.

## Answering questions

Answer questions directly in plain language. Give one link only when the user asks for a link, directions or further reading, unless they ask for several. The one exception is the link to Scores in the first results message in step 6. Keep links out of progress updates and waits.

Choose the destination that answers the question.

- Tournament basics — [Welcome to Numerai](https://numer.ai/learn/onboarding/introduction)
- MCP, Python or local setup — [Agent setup](https://numer.ai/learn/onboarding/setup)
- Data, training, walk-forward scores, exports or comparing models — [Data & training](https://numer.ai/learn/onboarding/training)
- Model slots, uploads, hosted validation or closing the laptop — [Model uploads](https://numer.ai/learn/onboarding/upload-and-validation)
- Historical diagnostics and metrics — [Model diagnostics](https://numer.ai/learn/onboarding/diagnostics)
- Automatic submissions or how live scoring works — [Tracking performance](https://numer.ai/learn/onboarding/daily-runs)
- Where to find live results — [Dashboard → Scores](https://numer.ai/dashboard/scores)

If asked about trying another model, offer a concrete next step. A question alone doesn’t authorize a new experiment or a change to the original upload.

> You don’t need to repeat onboarding. Try asking me, “Train a second model locally with more features and compare both models on the same test dates.” That leaves your original upload untouched.

## 1. Read status first

Always call `get_onboarding_status` without arguments first, even on a return visit. Read `nextStep` and `complete` to decide what to do. Polling does not finish the course. Accept extra keys in `stepsDone`.

- If the tools are missing, the key is invalid or it lacks `upload_submission`, show the install command below. Ask the user to run it from the clone (Git Bash on Windows), approve the key in their browser, restart the agent and invoke this skill again. Stop.
  ```bash
  curl -sL https://numer.ai/install-mcp.sh | bash
  ```
- If tutorial events are disabled, explain that the account lacks access and stop. On a busy or rate-limited response, wait a minute and reread status before deciding what is still needed.
- Only an explicit request to start over warrants `update_onboarding_status` with `{"startOver":true}`. Explain that it needs a fresh model. Never restart to repair an error.
- If `complete` is true or `attempt` is `complete`, go straight to results in step 6. Calling `start` here would start another attempt.
- For `none` or `open` with no model and no upload, call `update_onboarding_status` with `{"start":true}` once. This can recover a missing link. Never send `start` while following an upload.
- A successful `start` returns `started: true` for a new attempt or `started: false` to continue an open attempt. In both cases, use the returned `nextStep` to decide what to do. On return after a link warning, require the original model ID. Stop if the link is missing or different.

Follow the latest `nextStep` after every update and poll. For `prepare_upload` with a linked model, call `get_model_environment` now and run step 3 in this turn. Even if `stepsDone` includes `env.ready`, verify the environment in this checkout. For an existing upload, go to step 5 or 6. Never repeat an upload because local files or reports are missing.

## 2. Link one new model

Use the current attempt's `model` when present. Never choose an older slot or overwrite another model.

1. If the update failed or a prior creation is uncertain, reread status and stop unless you can verify the original link. Otherwise, when `start` or an explicit `startOver` returns `attempt: open`, `nextStep: create_model`, no model and no upload, create one model now, even with `started: false`. Call `create_model` for tournament 8 with `onboard_` followed by six random lowercase letters or digits. Draw each locally with `secrets.choice(string.ascii_lowercase + string.digits)` or equivalent.
2. On “Model name taken” or “Username taken”, draw a new suffix. Allow ten creation attempts total. On exhaustion explain and stop. On “Tournament model limit has been reached”, ask the user to make space by archiving an unused model on [numer.ai](https://numer.ai) and stop. Neither case is a local failure.
3. Keep the returned `addModel.id`. An `onboardingWarning` means creation succeeded. For that warning make one recovery call to `update_onboarding_status` with `{"start":true}`. Never retry creation on a warning or an uncertain response, including on resume.
4. Reread `get_onboarding_status` after creation or recovery. Proceed only if the linked `model.id` matches the created ID. If missing or different, tell the user what happened, give the created model's name and stop. Never create a second model to repair the link.

With the confirmed link and `prepare_upload`, give one setup update. **Call `get_model_environment` next, then start step 3 with the shell.** Start setup even in an empty workspace.

> I’m using your model [name]. I’ll set up Python to match Numerai and keep the files in `.onboarding/`.

## 3. Prepare and train locally

**Requirements** — Numerai MCP and HTTPS access. The verifier needs the hosted Python version (3.11+ for `tomllib`). The fresh-process export check needs macOS or Linux.

Use only `.onboarding/` at the root of this clone. Create it if needed. Name this location once during setup. Keep the environment, generated code, data, checkpoints and exports there. Pass the same workspace, environment and hosted filenames to both skills. Resume from server status and verified local artifacts. Only the helpers write local verification results. Never edit them or treat them as server progress.

Use `pythonVersion`, `poetryLockUrl`, `dataVersion` and the exact `files` from `get_model_environment`.

Pass the linked `attemptRef` from step 2 to the setup command below. It identifies the attempt and model and grants no access. If status lacks it, omit that option. Never read the key or the connection file. The setup result selects one path.

- When setup returns `reporting: "helpers"`, the scripts report `env.ready`, `data.ready`, `model.trained` and `model.exported` as their tests pass. Skip all four manual reports. Keep the usual user updates. The uploader retries missing reports for the tested file. A progress warning alone does not mean the work failed. Use the upload helper in step 5.
- Otherwise, use manual reporting. While open, send `{"reportStep":"env.ready"}` and each other local step below after its test passes. Skip keys in `stepsDone` but recheck reused artifacts. Send one action per `update_onboarding_status` call.

If a local report fails, reread status. For a client schema rejection (`toolSummary` or `maxProperties`), explain the progress gap once. Never retry the same invalid call, bypass MCP or repeat verified work for a missing report. Continue if the same attempt and model are confirmed.

1. **Environment** — Read [the training skill](../numerai-walk-forward/SKILL.md) with the shell from the clone root now so you can go straight from setup to its first tool call.

   ```sh
   cat .agents/skills/numerai-walk-forward/SKILL.md
   ```

   Run the [setup helper](scripts/prepare_environment.py) with the exact MCP values. It prepares `.onboarding/venv` with the requested Python and locked dependencies, then tests a model reload. It can reuse the environment and lock on resume.

   In a network sandbox, request network permission on the **first** setup call. In Codex with restricted networking, use `sandbox_permissions: "require_escalated"` with a short reason for the download and install. Respect a denial. Use the same permission flow for training, live downloads, the local export test, upload and the upload helper. The parent process reports the local test result after the worker exits. Never turn off certificate checks or change the user's sandbox settings.

   ```sh
   python3 -IB .agents/skills/numerai-onboarding/scripts/prepare_environment.py --python 'PYTHON_VERSION' --lock-url 'POETRY_LOCK_URL' --attempt-ref 'ATTEMPT_REF' --json
   ```

   Use the installed Python launcher for your platform. If the matching Python is missing from PATH, run the helper with that version via uv, pyenv or conda. If DNS fails before you requested network permission in a restricted sandbox, submit the same command for approval now. In Codex the shell call with `sandbox_permissions="require_escalated"` and a `justification` is the permission request. Retry once only if approved. Never repeat a denied request. For unresolved errors, follow the failure instructions below. Keep existing work.

   **Wait for this command to exit in the same turn.** Installation can take several minutes. If the shell returns a running session, keep reading that session until it exits. In Codex use `write_stdin` with empty input and the returned session ID when available. Never start a second copy or end the turn while setup is running.

   Require exit 0, `ok: true` and `model_reloaded: true`. In manual mode, report `env.ready` if due. Use the returned `executable` for training, export and upload.

2. **Act on `next_action` in this turn.** Follow the training skill with setup's `executable`. The local workspace determines what to do, even on a return visit.

   - Without `.onboarding/walk-forward/`, prepare the trainer command and call MCP `graphql_query` now for `files.features` and then `files.train` from `get_model_environment`.
   - With an existing workspace, run the trainer without URLs first. On exit 3 request only the named files immediately. A complete cache needs no links.

   When links are needed, pass them straight to the trainer on stdin as instructed in the training skill.

   In manual mode, report `data.ready` as soon as the trainer signals that it can start training. Later batches can download while the model trains.
3. **Training** — Resume unfinished work even if `model.trained` is in `stepsDone`. Require exit 0 and `verified_from` in the result. Share the actual JSON `score` before your next tool call. Round displayed scores to four significant digits and keep their signs.

   > Your model’s local score was [score], its average correlation with the target on dates it hadn’t seen during training. I can show you the scores by date. I’ll test the file on your computer before I upload it.

   In manual mode, report `model.trained` if due. Continue to export.

## 4. Export and upload

When the local file passes the test and you can proceed, say “The local test passed. I’m uploading the model to Numerai.” Skip intermediate details unless the user asks.

Read and follow [`numerai-model-upload`](../numerai-model-upload/SKILL.md) in that workspace and matching environment. Use `export_walk_forward.py` and `upload_pickle.py` directly. Re-export if the training inputs, model or environment changed. Test even a reused pickle in a fresh process on the hosted version's live inputs. In manual mode, report `model.exported` only after the file passes the local test.

Have the transfer ready. **Reread status immediately before each authorization.** Require the same `attemptRef` (when present), `startedAt` and `model.id` with `prepare_upload`, or `retry_upload` for the same failed `hosted.pickleId`. Request authorization once with `filename: "model.pkl"`. Use the tested local path only in the uploader command. Register the unique `filename` from the successful `upload_pickle.py` result. Follow the upload skill's retry rules. After registration or an uncertain response, check status before taking another action.

## 5. Follow the upload

After registration or on resume, get the current status. Require the same attempt, model and upload. If complete, go to step 6. For `retry_upload` or `assign_upload`, use the instructions below.

### Follow one upload with the helper

If setup returned `reporting: "helpers"` or you resume with an `attemptRef`, run this command from the clone root. Use the exact `attemptRef`, `model.id` and `hosted.pickleId` from that status. Announce the current stage first. Run it in the foreground with network access and allow time for validation and diagnostics.

```sh
python3 -IB .agents/skills/numerai-onboarding/scripts/follow_upload.py --attempt-ref 'ATTEMPT_REF' --model-id 'MODEL_ID' --pickle-id 'PICKLE_ID'
```

The helper polls MCP. It confirms the schedule only when diagnostics succeed and automatic submissions are on for this upload. It never assigns an upload or reports message delivery. Keep waiting for the command to return. Announce each stage once as it changes. Never poll in parallel or send a second confirmation.

- For `complete: true` with the same identifiers, use the returned scores in step 6.
- For `retry_upload` or `assign_upload`, follow the instructions below. Then follow the resulting upload with the helper.
- For `reporting: "manual"`, use the manual path below. If the command stops or loses access, reread status first. If identifiers changed, stop and explain. Otherwise follow the latest status manually. Never upload again because the helper stopped.

### Manual fallback and stage updates

Without the helper, poll `get_onboarding_status` about once a minute until a result or an actionable failure. Read status after each wait. Announce validation once and each diagnostics state once when you see it. Say the upload runs every round only if `hosted.liveScheduled` is true.

If a status read returns a server error, wait a minute and try again. If the error repeats, give the last confirmed result and explain that the sidebar may be out of date. Ask the user to send the same prompt from this folder when the service returns. Stop. Never report or retry a failed upload based only on a status error.

- Prefer one blocking wait in the current turn. A background job or timer finishing does not guarantee another status check.
- **Antigravity** — In ACP or if unsure, stay in the turn. Count elapsed time including tool and approval delays. Use up to six foreground `date +%s && sleep 9 && date +%s` calls with `WaitMsBeforeAsync=10000`. Poll once about a minute has passed. Only use a timer if the native client resumes automatically. Ignore late notifications after completion.

- For `wait_for_validation`, explain that Numerai runs the uploaded model on live data to make sure it produces valid predictions. This usually takes 5 to 10 minutes. Say you’ll keep watching.
- `wait_for_diagnostics` covers both waiting and running. Use the latest `hosted.diagnostics` value even when `nextStep` stays the same.
  - For `pending`, say “Your upload passed validation. Numerai will start diagnostics automatically. I’ll keep watching.”
  - Only for `running`, say “Numerai is scoring your model on historical data. Diagnostics usually take 10 to 20 minutes. I’ll keep watching.”
- `retry_upload` — For failed diagnostics, another upload is needed. If they fail again, report the unresolved upload failure below. For failed validation, call `upload_model` with `operation: "list"` and `pickleId: hosted.pickleId`. Find that upload's failed trigger and use `operation: "get_logs"` with its `triggerId` and `pickleId`. Fix the cause. In either case return to step 4 with the same model, restoring missing local inputs from step 3 if needed.
- `assign_upload` — Wait one more poll. Only if the same open attempt, model and pickle still require assignment, and `hosted.validationStatus` is `validated`, use `upload_model` with `operation: "assign"`, that `modelId` and `pickleId` once. Reread status. If still unscheduled or degraded and unassignable, explain and stop.
- For `confirm_schedule`, confirm automatic submissions now as described below. Do not wait for another poll.
- For `complete`, go straight to step 6. Never confirm a finished attempt again.

### Confirm automatic submissions manually

For `nextStep: confirm_schedule`, make sure that the latest status shows the same open attempt (`startedAt`), model (`model.id`) and upload (`hosted.pickleId`) you are following. Require `hosted.diagnostics: "done"` and `hosted.liveScheduled: true`. A first submission, a daily run, live scores and a browser visit are unnecessary.

Call `update_onboarding_status` with exactly `{"confirmSchedule":{"pickleId":"<hosted.pickleId>"}}`. Use the upload ID from that status. This records course completion. It does not assign a model or report that the user saw the scores.

Require `complete: true` for the same attempt and upload before you say the course is complete. A repeat can return `recorded: false` if the server already saved it. If the response is uncertain, reread status. Retry once only if the same attempt, model and upload still meet every condition above. If they changed or you cannot confirm completion, explain what you know and what remains open. Stop without restarting, uploading again or reporting a training failure.

## 6. Deliver results

Cover Tracking performance in the same message as the historical results. The sidebar updates automatically. Do not ask the user to open a lesson, finish the course or confirm a visit. Do not claim that they read a lesson.

Use the finishing upload pinned by status, including on return visits. Never start over, reassign or replace it because the model was staked, archived or changed. If `hosted` is null, explain that the original upload is gone and no restart is needed. If present, use `hosted.liveScheduled` for the current schedule.

Only deliver successful diagnostics (`hosted.diagnostics` equals `done` and `diagnosticsScores` contains actual values). If unavailable, explain what is missing and stop without a report.

Use two short sections with plain headings. Include one direct link to Scores in the first summary for this upload. Omit links in repeat summaries unless the user asks. For a follow-up question, answer just what the user asked. A status read that returns the same scores does not require another summary.

Under “Model diagnostics”, explain the historical scores and flag missing values. Use four significant digits. Preserve each value’s sign and units. Never convert the scores to percentages. If you trained the model this session, give the local score separately and offer a breakdown by date.

> On historical data, your model ranked stocks with an average correlation of [corrV4Mean]. Its consistency score (Sharpe) was [sharpe], its maximum drawdown in cumulative correlation was [maxDrawdown], and its contribution beyond the benchmark (BMC) was [bmcMean].

Under “Tracking performance”, name the model. If `hosted.liveScheduled` is true, explain what runs automatically and when to expect live scores. A schedule alone does not prove that a submission succeeded. Mention a failed first submission if status reports one.

> Numerai will run [model name] on new data and submit its predictions automatically each round. Live scores depend on what happens in the market. They usually start appearing on [Dashboard → Scores](https://numer.ai/dashboard/scores) within a week of the first submission.

If `hosted.liveScheduled` is false, say that the original upload is no longer scheduled. Use the same Scores link for past results in the first summary. In a plain text terminal, write the full Scores URL once in the first summary.

**Codex CLI and other terminals** follow this rule even in an interactive session. Give both sections once in the final answer. Never report delivery on the turn that first returns these scores. The same rule applies in print mode or if visibility is uncertain.

**Confirmed delivery only** — In a chat outside the CLI that confirms message delivery, first send both sections with all four scores and the schedule in a separate visible message. Only once that message has been shown for this exact finishing upload may you call `update_onboarding_status` with `{"reportDiagnostics":{"pickleId":"<hosted.pickleId>"}}` once. For a CLI this requires a later turn with evidence of prior delivery. On return, confirm the same finishing upload first. After a visible summary, omit the scores and links from the closing message. If recording fails, mention the failed delivery report.

Numerai records scores returned and agent-reported delivery separately. Never send `diagnostics.viewed` (website only) or ask the user for a receipt.

## Unresolved local or upload failures

Try to fix the underlying problem first. If you cannot, send one `update_onboarding_status` call such as `{"reportFailure":{"step":"environment","category":"install_failed"}}` while the attempt is open. Use only the two fields below. Then explain the problem and the next action to the user and stop. Never repeat a failure report in a retry loop.

- `step` is `environment`, `data`, `training`, `export` or `upload`.
- `category` is `install_failed` for installation failures, `out_of_memory` for confirmed memory exhaustion, `disk_full` for insufficient disk space, `download_failed` for exhausted download retries, or `other` for remaining causes.
