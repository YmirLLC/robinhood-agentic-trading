#!/bin/zsh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.chc.robinhood-agentic-trading.primary-v1-close"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
RUNNER="$PROJECT_ROOT/scripts/run_primary_v1_at_close.py"
LOG_DIR="$PROJECT_ROOT/logs/primary_v1_scheduler"

echo "Project: $PROJECT_ROOT"

if [[ ! -f "$PROJECT_ROOT/pyproject.toml" ]]; then
  echo "ERROR: pyproject.toml not found in $PROJECT_ROOT"
  exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv is not available in this shell."
  exit 127
fi

UV_BIN="$(command -v uv)"
echo "uv: $UV_BIN"

echo "Adding/pinning exchange-calendars..."
cd "$PROJECT_ROOT"
uv add "exchange-calendars==4.13.2"
uv sync

if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  echo "ERROR: expected project Python at $PROJECT_ROOT/.venv/bin/python"
  exit 3
fi

mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR" "$PROJECT_ROOT/data/scheduler/primary_v1"
chmod +x "$RUNNER"

# zsh login shell is used so the job can inherit environment variables you
# already export in ~/.zprofile / ~/.zshrc (for example OPENAI_API_KEY).
ZSH_COMMAND="source \"\$HOME/.zprofile\" 2>/dev/null || true; source \"\$HOME/.zshrc\" 2>/dev/null || true; export UV_BIN=\"$UV_BIN\"; cd \"$PROJECT_ROOT\"; exec \"$PROJECT_ROOT/.venv/bin/python\" \"$RUNNER\""

cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>

  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string>
    <string>-lc</string>
    <string>$ZSH_COMMAND</string>
  </array>

  <key>WorkingDirectory</key>
  <string>$PROJECT_ROOT</string>

  <key>StartInterval</key>
  <integer>60</integer>

  <key>RunAtLoad</key>
  <true/>

  <key>StandardOutPath</key>
  <string>$LOG_DIR/launchd.stdout.log</string>

  <key>StandardErrorPath</key>
  <string>$LOG_DIR/launchd.stderr.log</string>

  <key>ProcessType</key>
  <string>Background</string>

  <key>ThrottleInterval</key>
  <integer>10</integer>
</dict>
</plist>
PLIST

plutil -lint "$PLIST"

GUI_DOMAIN="gui/$(id -u)"
launchctl bootout "$GUI_DOMAIN/$LABEL" >/dev/null 2>&1 || true
launchctl bootstrap "$GUI_DOMAIN" "$PLIST"
launchctl enable "$GUI_DOMAIN/$LABEL"
launchctl kickstart -k "$GUI_DOMAIN/$LABEL"

echo
echo "Installed: $PLIST"
echo "Status:"
launchctl print "$GUI_DOMAIN/$LABEL" | head -40 || true
echo
echo "The agent checks once per minute and only runs research-cycle"
echo "from XNYS official close +15 minutes through +25 minutes."
echo
echo "Logs:"
echo "  $LOG_DIR/scheduler.log"
echo "  $LOG_DIR/launchd.stdout.log"
echo "  $LOG_DIR/launchd.stderr.log"
echo
echo "Daily success markers:"
echo "  $PROJECT_ROOT/data/scheduler/primary_v1/YYYY-MM-DD.done.json"
