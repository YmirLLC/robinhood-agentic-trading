#!/bin/zsh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.chc.robinhood-agentic-trading.primary-v1-close"

echo "=== launchd ==="
launchctl print "gui/$(id -u)/$LABEL" | head -60 || true

echo
echo "=== scheduler log ==="
tail -30 "$PROJECT_ROOT/logs/primary_v1_scheduler/scheduler.log" 2>/dev/null || echo "(no scheduler log yet)"

echo
echo "=== latest done marker ==="
LATEST="$(ls -t "$PROJECT_ROOT"/data/scheduler/primary_v1/*.done.json 2>/dev/null | head -1 || true)"
if [[ -n "$LATEST" ]]; then
  cat "$LATEST"
else
  echo "(no successful scheduled snapshot yet)"
fi
