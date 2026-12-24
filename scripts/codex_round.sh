#!/usr/bin/env bash
# Launch one proposal-agent round through the Codex CLI, holding one of
# XMARK_AGENT_SLOTS (default 3) flock slots until the Codex process exits, so that at
# most that many agent sessions run at once however many folds run in parallel.
# The lock is held by this script, which waits for Codex as a child process (a lock
# passed on through exec can be lost by launchers that do not keep inherited fds).
#   XMARK_CODEX       Codex launcher command, may include arguments (default: codex)
#   XMARK_AGENT_SLOTS number of concurrent sessions (default: 3)
#   XMARK_SLOT_DIR    lock directory (default: <repo>/.agent_slots)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLOTS="${XMARK_AGENT_SLOTS:-3}"
SLOT_DIR="${XMARK_SLOT_DIR:-$SCRIPT_DIR/../.agent_slots}"
mkdir -p "$SLOT_DIR"
read -r -a launcher <<< "${XMARK_CODEX:-codex}"
while :; do
  for ((i = 0; i < SLOTS; i++)); do
    exec 9>"$SLOT_DIR/slot_$i.lock"
    if flock -n 9; then
      "${launcher[@]}" "$@" </dev/null 9>&- &
      child=$!
      trap 'kill -TERM "$child" 2>/dev/null' TERM INT HUP
      wait "$child"; status=$?
      while kill -0 "$child" 2>/dev/null; do wait "$child"; status=$?; done
      exit "$status"
    fi
    exec 9>&-
  done
  sleep 5
done
