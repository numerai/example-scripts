"""Follow one upload through validation, diagnostics and schedule confirmation."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _numerai_milestones import (  # noqa: E402
    LOCAL_PORT,
    STATUS,
    UPDATE,
    Unavailable,
    connection,
    same_run,
)


class Changed(Exception):
    """Never switch attempts, models or uploads while waiting."""


def follow(client, ref, model_id, pickle_id, *, interval=60, polls=46):
    last = None
    confirmations = 0
    for index in range(polls):
        if index and last != "confirm_schedule":
            time.sleep(interval)
        status = client.call(STATUS, {})
        hosted = status.get("hosted") or {}
        model = status.get("model") or {}
        if (
            status.get("attemptRef") != ref
            or model.get("id") != model_id
            or hosted.get("pickleId") != pickle_id
        ):
            raise Changed
        step = status.get("nextStep")
        if step == "complete" and status.get("complete") is True:
            return status
        if status.get("attempt") != "open" or status.get("complete") is not False:
            raise Unavailable
        if step == "confirm_schedule":
            if (
                hosted.get("diagnostics") != "done"
                or hosted.get("liveScheduled") is not True
                or confirmations >= 2
            ):
                raise Unavailable
            confirmations += 1
            try:
                result = client.call(
                    UPDATE,
                    {"attemptRef": ref, "confirmSchedule": {"pickleId": pickle_id}},
                )
                same_run(result, ref)
                if (
                    result.get("complete") is True
                    and result.get("nextStep") == "complete"
                    and (result.get("model") or {}).get("id") == model_id
                    and (result.get("hosted") or {}).get("pickleId") == pickle_id
                ):
                    return result
            except Unavailable:
                # A dropped reply can follow a successful commit. Read first.
                pass
        elif step in ("retry_upload", "assign_upload"):
            return status
        elif step not in ("wait_for_validation", "wait_for_diagnostics"):
            raise Unavailable
        if step != last and step.startswith("wait_for_"):
            print(step, file=sys.stderr, flush=True)
        last = step
    raise Unavailable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt-ref", required=True)
    parser.add_argument("--model-id", type=UUID, required=True)
    parser.add_argument("--pickle-id", type=UUID, required=True)
    args = parser.parse_args()
    try:
        client = connection()
        if client is None:
            print(json.dumps({"reporting": "manual"}))
            return
        status = follow(
            client,
            args.attempt_ref,
            str(args.model_id),
            str(args.pickle_id),
            interval=8 if LOCAL_PORT in os.environ else 60,
        )
    except Changed:
        sys.exit(
            "The attempt, model or upload changed. Reread status before continuing."
        )
    except (Unavailable, AttributeError):
        sys.exit(
            "Cannot confirm progress. Read get_onboarding_status. Do not upload again."
        )
    print(json.dumps(status))


if __name__ == "__main__":
    main()
