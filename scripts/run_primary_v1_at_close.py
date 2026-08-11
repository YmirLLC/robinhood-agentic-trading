#!/usr/bin/env python3
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xcals


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "config" / "experiment.primary_v1.yaml"
STATE_DIR = PROJECT_ROOT / "data" / "scheduler" / "primary_v1"
LOG_DIR = PROJECT_ROOT / "logs" / "primary_v1_scheduler"

NY = ZoneInfo("America/New_York")
CALENDAR = xcals.get_calendar("XNYS")

# Capture 15 minutes after the official regular-session close.
CLOSE_DELAY = timedelta(minutes=15)

# If the first attempt fails, launchd will retry once per minute inside this window.
RETRY_WINDOW = timedelta(minutes=10)

STATE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def log_line(message: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat()
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (LOG_DIR / "scheduler.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def parse_cycle_output(stdout: str) -> dict[str, str | None]:
    def grab(label: str) -> str | None:
        m = re.search(rf"^{re.escape(label)}\s*:\s*(.+?)\s*$", stdout, re.MULTILINE)
        return m.group(1).strip() if m else None

    return {
        "experiment": grab("Experiment"),
        "manifest_hash": grab("Manifest"),
        "snapshot_id": grab("Snapshot"),
        "saved_path": grab("Saved"),
    }


def main() -> int:
    now_utc = datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(NY)
    session_date = now_ny.date().isoformat()

    # NYSE holiday/weekend: do nothing.
    if not CALENDAR.is_session(session_date):
        return 0

    close_ts = CALENDAR.session_close(session_date)
    market_close_utc = close_ts.to_pydatetime()
    if market_close_utc.tzinfo is None:
        market_close_utc = market_close_utc.replace(tzinfo=timezone.utc)

    target_utc = market_close_utc + CLOSE_DELAY
    window_end_utc = target_utc + RETRY_WINDOW

    if now_utc < target_utc or now_utc > window_end_utc:
        return 0

    done_path = STATE_DIR / f"{session_date}.done.json"
    if done_path.exists():
        return 0

    lock_path = STATE_DIR / f"{session_date}.lock"
    with lock_path.open("w", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0

        # Re-check after acquiring the lock.
        if done_path.exists():
            return 0

        if not MANIFEST.exists():
            log_line(f"ERROR manifest not found: {MANIFEST}")
            return 2

        uv_bin = os.environ.get("UV_BIN") or shutil.which("uv")
        if not uv_bin:
            log_line("ERROR uv not found. Ensure uv is available from your shell profile.")
            return 127

        command = [
            uv_bin,
            "run",
            "--with",
            ".",
            "trading-agent",
            "research-cycle",
            "--manifest",
            str(MANIFEST.relative_to(PROJECT_ROOT)),
        ]

        run_started_utc = datetime.now(timezone.utc)
        run_started_ny = run_started_utc.astimezone(NY)
        day_log = LOG_DIR / f"{session_date}.research-cycle.log"

        log_line(
            "RUN "
            f"session={session_date} "
            f"official_close={market_close_utc.astimezone(NY).isoformat()} "
            f"started={run_started_ny.isoformat()}"
        )

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")

        try:
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                text=True,
                capture_output=True,
                timeout=30 * 60,
            )
        except subprocess.TimeoutExpired as exc:
            with day_log.open("a", encoding="utf-8") as fh:
                fh.write(f"\nTIMEOUT after {exc.timeout} seconds\n")
            log_line("ERROR research-cycle timed out; launchd may retry within the close window.")
            return 124

        with day_log.open("a", encoding="utf-8") as fh:
            fh.write("\n===== STDOUT =====\n")
            fh.write(result.stdout or "")
            fh.write("\n===== STDERR =====\n")
            fh.write(result.stderr or "")
            fh.write(f"\n===== EXIT {result.returncode} =====\n")

        if result.returncode != 0:
            log_line(
                f"ERROR research-cycle exit={result.returncode}; "
                "launchd may retry within the close window."
            )
            return result.returncode

        parsed = parse_cycle_output(result.stdout or "")
        completed_utc = datetime.now(timezone.utc)

        done_record = {
            "session_date": session_date,
            "calendar": "XNYS",
            "official_market_close_ny": market_close_utc.astimezone(NY).isoformat(),
            "target_capture_time_ny": target_utc.astimezone(NY).isoformat(),
            "run_started_ny": run_started_ny.isoformat(),
            "run_completed_ny": completed_utc.astimezone(NY).isoformat(),
            "command": command,
            **parsed,
        }
        done_path.write_text(
            json.dumps(done_record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        log_line(
            "SUCCESS "
            f"snapshot={parsed.get('snapshot_id')} "
            f"manifest={parsed.get('manifest_hash')} "
            f"saved={parsed.get('saved_path')}"
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
