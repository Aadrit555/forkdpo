"""Example Python agent instrumented with the ForkDPO SDK."""

from forkdpo import ForkDPO


def main() -> None:
    client = ForkDPO(endpoint="http://127.0.0.1:8787", project="python-support-demo")
    with client.trace("resolve_ticket_104") as trace:
        trace.user_message("Resolve ticket #104")
        trace.tool_call("get_ticket", {"ticket_id": 104})
        trace.tool_result(
            {"ticket_id": 104, "status": "open", "title": "SSO login failing"},
            tool_name="get_ticket",
            success=True,
        )
        trace.assistant_message("Ticket 104 inspected; ready for assignment.")
        trace.outcome(succeeded=True, details={"ticket_id": 104})
    client.close()


if __name__ == "__main__":
    main()
