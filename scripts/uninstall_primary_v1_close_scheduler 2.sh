#!/bin/zsh
set -euo pipefail

LABEL="com.chc.robinhood-agentic-trading.primary-v1-close"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
GUI_DOMAIN="gui/$(id -u)"

launchctl bootout "$GUI_DOMAIN/$LABEL" >/dev/null 2>&1 || true
rm -f "$PLIST"

echo "Removed $LABEL"
echo "Project logs/data were left intact."
