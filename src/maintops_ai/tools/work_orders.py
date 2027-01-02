"""Work orders: drafts only, for an engineer to approve."""

from contextlib import closing

from maintops_ai.equipment.database import connect_read_only
from maintops_ai.tools.registry import load_equipment, unknown_motor
from maintops_ai.tools.schemas import DraftWorkOrder


def draft_work_order(args: DraftWorkOrder) -> dict:
    """Build the draft only: it is not written to the database and needs an engineer's approval."""
    with closing(connect_read_only()) as conn:
        eq = load_equipment(conn, args.motor_id)
        if eq is None:
            return unknown_motor(conn, args.motor_id)
    return {
        "work_order_draft": {**args.model_dump(), "motor_name": eq["name"], "location": eq["location"]},
        "status": "draft - pending engineer approval",
        "saved": False,
    }
