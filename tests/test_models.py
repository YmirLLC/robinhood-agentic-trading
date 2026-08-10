from datetime import datetime, timezone
from uuid import uuid4

from robinhood_agent.models import RobinhoodSnapshot, ToolObservation


def test_snapshot_is_read_only():
    snapshot = RobinhoodSnapshot(
        snapshot_id=uuid4(),
        captured_at=datetime.now(timezone.utc),
        mcp_url="https://agent.robinhood.com/mcp/trading",
        tool_catalog=[],
        observations={
            "get_accounts": ToolObservation(tool_name="get_accounts", status="ok", response={})
        },
    )
    assert snapshot.access_mode == "read_only"
    assert snapshot.schema_version == "0.2"
