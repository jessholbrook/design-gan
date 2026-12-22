#!/usr/bin/env bash
# Fail if the live app has a run in progress. A deploy restarts the app, which
# would lose that run.
set -euo pipefail

# An unreachable app must not block the deploy that would fix it.
if ! runs=$(curl -fsS --max-time 60 --retry 2 "$APP_URL/api/runs"); then
  echo "::warning::Could not reach the live app to check for runs. Deploying anyway."
  exit 0
fi
active=$(jq -r '[.[] | select(.status == "running") | "#\(.id)"] | join(", ")' <<<"$runs")
if [ -n "$active" ]; then
  echo "::error::Run $active is in progress, so nothing was deployed. Try again when it finishes, or tick the force option."
  exit 1
fi
