from datetime import datetime
from typing import Any, Literal, TypedDict
import os
import sys
import uuid
from pathlib import Path
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langchain_groq import ChatGroq
from langchain.messages import HumanMessage, SystemMessage

# Load the Groq key from the project-root .env without adding a runtime dependency.
if "__file__" in globals():
    project_root = Path(__file__).resolve().parents[2]
else:
    # Jupyter does not define __file__; locate the project from the notebook's cwd.
    project_root = Path.cwd().resolve()
    for candidate in (project_root, *project_root.parents):
        if (candidate / ".env").is_file():
            project_root = candidate
            break

# Make the project-root `skills` package importable when run from anywhere.
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from skills.calendar import Calendar  # noqa: E402  (no Google sign-in happens at import)
from skills.gmail import Mail  # noqa: E402

env_path = project_root / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip().lower() == "groq_api_key":
            os.environ.setdefault("GROQ_API_KEY", value.strip().strip("\"'"))
            break

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError(
        "Groq API key not found. Add GROQ_API_KEY=<your key> to the project-root .env file."
    )


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_key,
    temperature=0.7,
)


class AssistantState(TypedDict, total=False):
    """Shared state passed between orchestrator graph nodes."""

    query: str
    sender: str
    intent: Literal["email", "calendar", "general"]
    to: str
    subject: str
    msg_plain: str
    msg_html: str
    approved: bool
    sent_id: str
    calendar_action: Literal["create", "list"]
    event: dict
    time_min: str
    time_max: str
    event_id: str
    event_link: str
    events: list[dict]
    response: str


class User_Input(BaseModel):
    query: str = Field(description="The user's query")

class IntentResult(BaseModel):
    intent: Literal["email", "calendar", "general"] = Field(
        description="The primary intent of the user's request"
    )

def classify_intent(query: str) -> Literal["email", "calendar", "general"]:
    system_message = """
    You are the intent classifier for LAPA, a personal AI assistant.

    Classify the user's request into exactly one category:

    - email: Reading, searching, drafting, sending, replying to,
      or managing emails.
    - calendar: Creating, scheduling, viewing, updating, or
      cancelling calendar events, meetings, or appointments.
    - general: Questions, explanations, coding help, advice,
      and requests unrelated to email or calendar operations.

    Identify the primary intent, not merely keywords.
    If the user requests both email and calendar operations,
    choose the primary action. If neither takes priority, choose calendar.
    Questions about email or calendars as concepts are general.

    Do not execute actions. Only classify the request.
    """

    result = llm.with_structured_output(
        IntentResult
    ).invoke([
        SystemMessage(content=system_message),
        HumanMessage(content=query),
    ])

    return result.intent

#state
class EmailDraft(BaseModel):
    sender: str = Field(
        description="Authenticated sender email address"
    )
    to: str = Field(
        description="Recipient email address"
    )
    subject: str = Field(
        description="Email subject"
    )
    msg_plain: str = Field(
        description="Plain-text email body"
    )
    msg_html: str = Field(
        description="HTML version of the same email body"
    )

def email_details(state: AssistantState) -> AssistantState:
    system_message = """
        Fields:
        - sender: Use the authenticated sender provided in the state. If it is
          missing, leave it empty; never infer it from the request.
        - to: Extract the recipient email address if provided.
        - subject: Extract the requested subject, or create a concise
          subject if the user requests an email but provides none.
        - msg_plain: Extract or draft the plain-text email body.
        - msg_html: Create an HTML version of the same email body.

        Rules:
        1. Preserve the user's intended meaning.
        2. Never invent email addresses.
        3. Never guess the sender's identity.
        4. If the recipient is unknown, leave it empty.
        5. Do not send the email.
    """

    sender = state.get("sender", "")
    result = llm.with_structured_output(
        EmailDraft
    ).invoke([
        SystemMessage(content=system_message),
        HumanMessage(content=f"Authenticated sender: {sender}\n\nRequest: {state['query']}"),
    ])

    return {
        "sender": sender,
        "to": result.to,
        "subject": result.subject,
        "msg_plain": result.msg_plain,
        "msg_html": result.msg_html,
    }


def confirm_email(state: AssistantState) -> AssistantState:
    """Pause the graph and ask the user to approve the draft before sending.

    Resume with Command(resume=...), where the value is "yes"/"no", a bool, or
    a dict such as {"approved": True, "to": "a@b.com"} to fill or fix fields.
    """
    draft = {
        key: state.get(key, "")
        for key in ("sender", "to", "subject", "msg_plain", "msg_html")
    }
    answer: Any = interrupt(
        {"kind": "email", "question": "Send this email?", "draft": draft}
    )

    edits: dict = {}
    if isinstance(answer, dict):
        edits = {k: v for k, v in answer.items() if k in draft and v}
        approved = bool(answer.get("approved"))
    elif isinstance(answer, bool):
        approved = answer
    else:
        approved = str(answer).strip().lower() in {"y", "yes", "send"}

    if not approved:
        return {**edits, "approved": False, "response": "Email not sent: cancelled."}

    final = {**draft, **edits}
    missing = [k for k in ("sender", "to") if not final[k].strip()]
    if missing:
        return {
            **edits,
            "approved": False,
            "response": f"Email not sent: missing {', '.join(missing)}.",
        }
    return {**edits, "approved": True}


def route_confirmation(state: AssistantState) -> Literal["send", "cancel"]:
    return "send" if state.get("approved") else "cancel"


def send_email(state: AssistantState) -> AssistantState:
    """Send the approved draft. Report success only if Gmail accepted it."""
    try:
        message = Mail().send_mail(
            sender=state["sender"],
            to=state["to"],
            subject=state.get("subject", ""),
            body=state.get("msg_plain", ""),
            html=state.get("msg_html") or None,
        )
    except Exception as error:
        return {"response": f"Email not sent: {error}"}
    return {"sent_id": message.id, "response": "Email sent."}


def route_intent(state: AssistantState) -> Literal["email", "calendar", "general"]:
    """Choose the next node from the intent stored by the classifier."""
    return state["intent"]


EVENT_FIELDS = ("summary", "start", "end", "location", "description", "attendees")


class CalendarDetails(BaseModel):
    action: Literal["create", "list"] = Field(
        description="create to add a new event, list to show existing events"
    )
    summary: str = Field(default="", description="Event title (create only)")
    start: str = Field(
        default="",
        description="Event start as ISO 8601 local time, e.g. 2026-12-15T14:00:00 (create only)",
    )
    end: str = Field(
        default="",
        description="Event end as ISO 8601 local time; empty if not stated (create only)",
    )
    location: str = Field(default="", description="Event location, if given")
    description: str = Field(default="", description="Event notes, if given")
    attendees: list[str] = Field(
        default_factory=list,
        description="Attendee email addresses stated in the request",
    )
    time_min: str = Field(
        default="",
        description="Start of the window to list, ISO 8601 local time (list only)",
    )
    time_max: str = Field(
        default="",
        description="End of the window to list, ISO 8601 local time (list only)",
    )


def calendar_details(state: AssistantState) -> AssistantState:
    """Ask the LLM what calendar action is wanted and pull out its details."""
    now = datetime.now().astimezone()
    system_message = f"""
        You extract calendar actions for LAPA, a personal assistant.
        The current local date and time is {now.strftime("%A %Y-%m-%d %H:%M")}
        (UTC offset {now.strftime("%z")}). Resolve relative dates such as
        "tomorrow" or "next Friday" against it.

        Choose the action:
        - create: the user wants to add, schedule or book an event.
        - list: the user wants to see, check or ask about existing events.

        Rules:
        1. Write every date and time as ISO 8601 local time without an
           offset, for example 2026-12-15T14:00:00.
        2. For create, leave end empty if the user gave no end or duration.
        3. For list, set time_min and time_max to the window the user asked
           about. If they gave no window, leave both empty.
        4. Never invent attendee email addresses.
        5. Do not create or change any event.
    """

    result = llm.with_structured_output(CalendarDetails).invoke([
        SystemMessage(content=system_message),
        HumanMessage(content=state["query"]),
    ])

    if result.action == "list":
        return {
            "calendar_action": "list",
            "time_min": result.time_min,
            "time_max": result.time_max,
        }
    return {
        "calendar_action": "create",
        "event": {field: getattr(result, field) for field in EVENT_FIELDS},
    }


def route_calendar_action(state: AssistantState) -> Literal["create", "list"]:
    return state.get("calendar_action", "create")


def confirm_event(state: AssistantState) -> AssistantState:
    """Pause the graph and ask the user to approve the event before creating it.

    Resume with Command(resume=...), where the value is "yes"/"no", a bool, or
    a dict such as {"approved": True, "start": "2026-12-15T15:00:00"} to fill
    or fix fields.
    """
    draft = {field: state.get("event", {}).get(field, "") for field in EVENT_FIELDS}
    draft["attendees"] = draft["attendees"] or []
    answer: Any = interrupt(
        {"kind": "event", "question": "Create this event?", "draft": draft}
    )

    edits: dict = {}
    if isinstance(answer, dict):
        edits = {k: v for k, v in answer.items() if k in draft and v}
        approved = bool(answer.get("approved"))
    elif isinstance(answer, bool):
        approved = answer
    else:
        approved = str(answer).strip().lower() in {"y", "yes", "create"}

    final = {**draft, **edits}
    if not approved:
        return {"event": final, "approved": False, "response": "Event not created: cancelled."}

    missing = [k for k in ("summary", "start") if not str(final[k]).strip()]
    if missing:
        return {
            "event": final,
            "approved": False,
            "response": f"Event not created: missing {', '.join(missing)}.",
        }
    return {"event": final, "approved": True}


def create_event(state: AssistantState) -> AssistantState:
    """Create the approved event. Report success only if Google accepted it."""
    event = state["event"]
    try:
        created = Calendar().create_event(
            summary=event["summary"],
            start=event["start"],
            end=event.get("end") or None,
            description=event.get("description", ""),
            location=event.get("location", ""),
            attendees=event.get("attendees") or None,
        )
    except Exception as error:
        return {"response": f"Event not created: {error}"}
    return {
        "event_id": created["id"],
        "event_link": created.get("htmlLink", ""),
        "response": f"Event created: {event['summary']}.",
    }


def _event_line(event: dict) -> str:
    start = event.get("start", {})
    when = start.get("dateTime") or start.get("date", "")
    if "T" in when:
        # Show the time in the local timezone, whatever offset Google sent.
        when = datetime.fromisoformat(when).astimezone().strftime("%a %d %b %H:%M")
    return f"- {when}  {event.get('summary', '(no title)')}"


def list_events(state: AssistantState) -> AssistantState:
    """Read events in the requested window. Read-only, so no confirm step."""
    try:
        events = Calendar().list_events(
            time_min=state.get("time_min") or None,
            time_max=state.get("time_max") or None,
        )
    except Exception as error:
        return {"response": f"Could not read the calendar: {error}"}
    if not events:
        return {"events": [], "response": "No events found."}
    return {
        "events": events,
        "response": "\n".join(_event_line(event) for event in events),
    }


def general_response(state: AssistantState) -> AssistantState:
    result = llm.invoke([HumanMessage(content=state["query"])])
    return {"response": str(result.content)}


def build_graph():
    workflow = StateGraph(AssistantState)
    workflow.add_node(
        "classify_intent",
        lambda state: {"intent": classify_intent(state["query"])},
    )
    workflow.add_node("email_details", email_details)
    workflow.add_node("confirm_email", confirm_email)
    workflow.add_node("send_email", send_email)
    workflow.add_node("calendar_details", calendar_details)
    workflow.add_node("confirm_event", confirm_event)
    workflow.add_node("create_event", create_event)
    workflow.add_node("list_events", list_events)
    workflow.add_node("general_response", general_response)

    workflow.add_edge(START, "classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "email": "email_details",
            "calendar": "calendar_details",
            "general": "general_response",
        },
    )
    workflow.add_edge("email_details", "confirm_email")
    workflow.add_conditional_edges(
        "confirm_email",
        route_confirmation,
        {"send": "send_email", "cancel": END},
    )
    workflow.add_edge("send_email", END)
    workflow.add_conditional_edges(
        "calendar_details",
        route_calendar_action,
        {"create": "confirm_event", "list": "list_events"},
    )
    workflow.add_conditional_edges(
        "confirm_event",
        route_confirmation,
        {"send": "create_event", "cancel": END},
    )
    workflow.add_edge("create_event", END)
    workflow.add_edge("list_events", END)
    workflow.add_edge("general_response", END)
    # The checkpointer lets the graph pause at a confirm step and resume later.
    return workflow.compile(checkpointer=InMemorySaver())


chain = build_graph()


def _ask_email(draft: dict) -> dict:
    print("\n--- Draft email ---")
    print(f"From:    {draft['sender'] or '(missing)'}")
    print(f"To:      {draft['to'] or '(missing)'}")
    print(f"Subject: {draft['subject']}")
    print(f"\n{draft['msg_plain']}\n-------------------")

    answer: dict = {}
    for field in ("sender", "to"):
        if not draft[field]:
            answer[field] = input(f"{field.capitalize()} address: ").strip()
    answer["approved"] = input("Send this email? [y/N] ").strip().lower() in {"y", "yes"}
    return answer


def _ask_event(draft: dict) -> dict:
    print("\n--- New event ---")
    print(f"Title:     {draft['summary'] or '(missing)'}")
    print(f"Start:     {draft['start'] or '(missing)'}")
    print(f"End:       {draft['end'] or '(one hour after start)'}")
    if draft["location"]:
        print(f"Location:  {draft['location']}")
    if draft["attendees"]:
        print(f"Attendees: {', '.join(draft['attendees'])}")
    if draft["description"]:
        print(f"Notes:     {draft['description']}")
    print("-----------------")

    answer: dict = {}
    if not draft["summary"]:
        answer["summary"] = input("Title: ").strip()
    if not draft["start"]:
        answer["start"] = input("Start (YYYY-MM-DDTHH:MM): ").strip()
    answer["approved"] = input("Create this event? [y/N] ").strip().lower() in {"y", "yes"}
    return answer


def run(query: str, sender: str = "") -> AssistantState:
    """Run one request from the terminal, asking before any email or event goes out."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = chain.invoke({"query": query, "sender": sender}, config)

    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        ask = _ask_event if request.get("kind") == "event" else _ask_email
        result = chain.invoke(Command(resume=ask(request["draft"])), config)

    print(result.get("response", ""))
    return result


if __name__ == "__main__":
    # Windows consoles may not use UTF-8; don't crash on LLM characters like "‑".
    sys.stdout.reconfigure(errors="replace")
    run(input("What can I do for you? "), sender=os.getenv("GMAIL_SENDER", ""))

