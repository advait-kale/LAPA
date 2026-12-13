# Health checks for /health and the live tests. All of them are read-only.
import sqlite3

from langchain.messages import HumanMessage


def check_memory() -> str:
    from LAPA.graph.orchestrator import MEMORY_PATH

    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(MEMORY_PATH)) as db:
        db.execute("select 1").fetchone()
    return str(MEMORY_PATH)


def check_llm() -> str:
    from LAPA.graph.orchestrator import get_llm

    reply = get_llm().invoke([HumanMessage(content="Reply with the single word OK.")])
    if not str(reply.content).strip():
        raise RuntimeError("the model sent back an empty reply")
    return "model answered"


def check_gmail() -> str:
    from skills.gmail import Mail
    from skills.google_auth import get_credentials

    gmail = Mail(credentials=get_credentials(interactive=False)).gmail
    profile = gmail.service.users().getProfile(userId="me").execute()
    return f"signed in as {profile.get('emailAddress', '?')}"


def check_calendar() -> str:
    from skills.calendar import Calendar
    from skills.google_auth import get_credentials

    events = Calendar(credentials=get_credentials(interactive=False)).list_events(max_results=1)
    return "next event found" if events else "no upcoming events"


CHECKS = {
    "Memory": check_memory,
    "LLM": check_llm,
    "Gmail": check_gmail,
    "Calendar": check_calendar,
}


def run_checks(checks: dict | None = None) -> list[tuple[str, bool, str]]:
    results = []
    for name, check in (checks or CHECKS).items():
        try:
            results.append((name, True, check()))
        except Exception as error:
            results.append((name, False, str(error) or type(error).__name__))
    return results
