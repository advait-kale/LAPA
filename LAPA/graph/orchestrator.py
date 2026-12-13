from datetime import datetime, timedelta
from typing import Annotated, Any, Literal, TypedDict
import sqlite3
import sys
import uuid
from pathlib import Path
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

# so `LAPA` and `skills` import when this file is run directly
project_root = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from LAPA import config  # noqa: E402
from skills.calendar import Calendar  # noqa: E402
from skills.gmail import Mail  # noqa: E402

MEMORY_PATH = config.MEMORY_PATH
HISTORY_LIMIT = 10
REPLY_LIMIT = 600
INBOX_BUDGET = 12000

_llm = None


# lazy so importing doesn't need a key (tests swap in a fake)
def get_llm():
    global _llm
    if _llm is None:
        _llm = make_llm()
    return _llm


def make_llm():
    if config.PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=config.MODEL, base_url=config.OLLAMA_BASE_URL, temperature=config.TEMPERATURE)
    if config.PROVIDER != "groq":
        raise RuntimeError(f"Unknown LAPA_PROVIDER {config.PROVIDER!r}. Use groq or ollama.")
    if not config.GROQ_API_KEY:
        raise RuntimeError(f"No Groq API key. Add GROQ_API_KEY=... to {config.HOME / '.env'}")
    from langchain_groq import ChatGroq

    return ChatGroq(model=config.MODEL, api_key=config.GROQ_API_KEY, temperature=config.TEMPERATURE)


Intent = Literal["email", "inbox", "calendar", "general"]
CalendarAction = Literal["create", "list", "update", "delete"]


# State
# saved per thread, so messages and known_events carry over between turns
class AssistantState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    sender: str
    intent: Intent
    to: str
    subject: str
    msg_plain: str
    msg_html: str
    approved: bool
    sent_id: str
    calendar_action: CalendarAction
    event: dict
    time_min: str
    time_max: str
    event_id: str
    event_link: str
    events: list[dict]
    known_events: list[dict]
    target_event: dict
    changes: dict
    unread_only: bool
    inbox_query: str
    max_results: int
    emails: list[dict]
    last_email_ids: list[str]
    read_full: bool
    same_emails: bool
    response: str


def new_turn(query: str, sender: str = "") -> AssistantState:
    # reset per-turn fields, keep the rest
    return {
        "query": query,
        "sender": sender,
        "messages": [HumanMessage(content=query)],
        "approved": False,
        "response": "",
        "target_event": {},
        "changes": {},
    }


def conversation(state: AssistantState) -> list[AnyMessage]:
    history = list(state.get("messages", []))[-HISTORY_LIMIT:]
    query = state.get("query", "")
    if not history or history[-1].content != query:
        history.append(HumanMessage(content=query))
    return history


class UnclearRequest(Exception):
    pass


def history_text(state: AssistantState) -> str:
    # earlier turns as one block of text, so the model fills in the schema
    # instead of carrying on the chat
    lines = []
    for message in list(state.get("messages", []))[-HISTORY_LIMIT:]:
        text = str(message.content)
        if isinstance(message, AIMessage):
            text = text if len(text) <= REPLY_LIMIT else text[:REPLY_LIMIT] + " ..."
            lines.append(f"LAPA: {text}")
        else:
            lines.append(f"User: {text}")
    query = state.get("query", "")
    if lines and lines[-1] == f"User: {query}":
        lines.pop()
    earlier = "\n".join(lines) or "(nothing yet)"
    return f"Earlier conversation:\n{earlier}\n\nLatest request: {query}"


def fill(schema, system_message: str, state: AssistantState):
    """ Structured LLM call, retried once with Groq's json schema mode. """
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=history_text(state)),
    ]
    try:
        return get_llm().with_structured_output(
            schema
        ).invoke(messages)
    except Exception:
        pass
    try:
        return get_llm().with_structured_output(
            schema, method="json_schema"
        ).invoke(messages)
    except Exception as error:
        raise UnclearRequest("I couldn't work out that request. Try saying it another way.") from error


class IntentResult(BaseModel):
    intent: Intent = Field(description="The primary intent of the user's request")


def classify_intent(state: AssistantState) -> Intent:
    system_message = """
    You are the intent classifier for LAPA, a personal AI assistant.

    Classify the user's latest request into exactly one category:

    - email: Writing, drafting, sending or replying to an email.
    - inbox: Reading, checking, searching or summarizing emails the user
      has received, e.g. "any new mail?" or "summarize my unread emails".
      Follow-ups about an email just shown ("summarize this", "any dates in
      that mail?") are inbox too.
    - calendar: Creating, viewing, moving, updating or cancelling
      calendar events, meetings or appointments.
    - general: Questions, explanations, coding help, advice,
      and requests unrelated to email or calendar operations.

    Earlier messages are context. Use them to understand follow-ups such as
    "move that to 4pm" or "cancel it", which refer to something said before.
    Identify the primary intent, not merely keywords.
    If neither email nor calendar takes priority, choose calendar.
    Questions about email or calendars as concepts are general.

    Do not execute actions. Only classify the request.
    """

    return fill(IntentResult, system_message, state).intent


def classify(state: AssistantState) -> AssistantState:
    return {"intent": classify_intent(state)}


# Email


class EmailDraft(BaseModel):
    to: str = Field(description="Recipient email address")
    subject: str = Field(description="Email subject")
    msg_plain: str = Field(description="Plain-text email body")
    msg_html: str = Field(description="HTML version of the same email body")


def email_details(state: AssistantState) -> AssistantState:
    system_message = """
        Fields:
        - to: Extract the recipient email address if provided.
        - subject: Extract the requested subject, or create a concise
          subject if the user requests an email but provides none.
        - msg_plain: Extract or draft the plain-text email body.
        - msg_html: Create an HTML version of the same email body.

        Rules:
        1. Preserve the user's intended meaning.
        2. Never invent email addresses.
        3. If the recipient is unknown, leave it empty.
        4. Do not send the email.
        5. Earlier messages are context; draft the email the latest message asks for.
    """

    result = fill(EmailDraft, system_message, state)

    return {
        "sender": state.get("sender", ""),
        "to": result.to,
        "subject": result.subject,
        "msg_plain": result.msg_plain,
        "msg_html": result.msg_html,
    }


def check_approval(answer: Any, yes_words: set[str]) -> tuple[bool, dict]:
    # resume value is "yes"/"no", a bool, or {"approved": ..., <field>: <fix>}
    if isinstance(answer, dict):
        edits = {k: v for k, v in answer.items() if k != "approved" and v}
        return bool(answer.get("approved")), edits
    if isinstance(answer, bool):
        return answer, {}
    return str(answer).strip().lower() in yes_words, {}


def confirm_email(state: AssistantState) -> AssistantState:
    draft = {
        key: state.get(key, "")
        for key in ("sender", "to", "subject", "msg_plain", "msg_html")
    }
    answer = interrupt({"kind": "email", "question": "Send this email?", "draft": draft})
    approved, edits = check_approval(answer, {"y", "yes", "send"})
    edits = {k: v for k, v in edits.items() if k in draft}

    if not approved:
        return {**edits, "approved": False, "response": "Email not sent: cancelled."}

    final = {**draft, **edits}
    # no sender is fine, Gmail sends from the signed-in account
    if not final["to"].strip():
        return {**edits, "approved": False, "response": "Email not sent: missing to."}
    return {**edits, "approved": True}


#Gate
def route_confirmation(state: AssistantState) -> Literal["send", "cancel"]:
    return "send" if state.get("approved") else "cancel"


def send_email(state: AssistantState) -> AssistantState:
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


# Inbox


class InboxDetails(BaseModel):
    unread_only: bool = Field(
        default=False, description="True if the user asked only about unread or new mail"
    )
    query: str = Field(
        default="",
        description="Gmail search terms, e.g. 'litcoder', 'from:sam' or 'newer_than:2d'; empty if none",
    )
    max_results: int = Field(
        default=10, description="How many emails to look at, 1 to 25"
    )
    read_full: bool = Field(
        default=False, description="True if the user asks about one email or what an email says"
    )
    same_emails: bool = Field(
        default=False, description="True if the user means the emails already talked about"
    )


def inbox_details(state: AssistantState) -> AssistantState:
    system_message = f"""
        You turn a request to check email into Gmail search settings.

        Emails already talked about in this conversation:
        {last_emails_line(state)}

        - unread_only: true if the user asks about unread or new email.
        - query: Gmail search terms when the user narrows it down.
          Rules:
          1. If the user names a topic, company or keyword ("the litcoder mail",
             "anything about my internship"), put those words in the query,
             e.g. "litcoder" or "internship". Don't add an age limit for these.
          2. Sender: "from:sam@example.com" or "from:sam".
          3. Subject: "subject:invoice". Age: "newer_than:1d" only when the user
             says today, this week and so on.
          4. Leave it empty for a plain "check my inbox".
        - max_results: how many emails; 10 unless the user says otherwise,
          1 for "my last mail" or "the latest email", 5 when the user asks
          about one topic.
        - read_full: true when the user asks about one email or what it says
          ("what is my last mail", "what does it say", "any dates in it",
          "summarize this"). False for a plain list or overview.
        - same_emails: true when the user points back at emails already talked
          about ("this", "that mail", "it", "summarize this"). Then the other
          fields don't matter.

        You only read email. Never send, delete or change anything.
    """
    result = fill(InboxDetails, system_message, state)
    same = result.same_emails and bool(state.get("last_email_ids"))
    return {
        "unread_only": result.unread_only,
        "inbox_query": result.query.strip(),
        "max_results": max(1, min(result.max_results or 10, 25)),
        "read_full": result.read_full or same,
        "same_emails": same,
    }


def last_emails_line(state: AssistantState) -> str:
    emails = [mail for mail in state.get("emails", []) if mail.get("id") in state.get("last_email_ids", [])]
    if not emails:
        return "(none)"
    return "\n        ".join(f"- {mail['subject']} (from {mail['from']})" for mail in emails)


def read_inbox(state: AssistantState) -> AssistantState:
    try:
        if state.get("same_emails"):
            emails = Mail().get_messages(state["last_email_ids"])
        else:
            emails = Mail().list_messages(
                unread_only=state.get("unread_only", False),
                query=state.get("inbox_query", ""),
                max_results=state.get("max_results", 10),
                with_body=bool(state.get("inbox_query")) or state.get("read_full", False),
            )
    except Exception as error:
        return {"emails": [], "response": f"Could not read the inbox: {error}"}
    if not emails:
        what = "unread emails" if state.get("unread_only") else "emails"
        return {"emails": [], "response": f"No matching {what}."}
    return {"emails": emails, "last_email_ids": [mail["id"] for mail in emails]}


def route_inbox(state: AssistantState) -> Literal["summarize", "done"]:
    return "summarize" if state.get("emails") else "done"


def email_listing(emails: list[dict]) -> str:
    # split a fixed budget between bodies so the prompt stays small
    budget = max(800, INBOX_BUDGET // len(emails))
    blocks = []
    for mail in emails:
        text = mail.get("body") or mail.get("snippet", "")
        if len(text) > budget:
            text = text[:budget] + "\n[cut]"
        blocks.append(
            f"From: {mail['from']}\nSubject: {mail['subject']}\nDate: {mail['date']}\n"
            f"{'(unread) ' if mail.get('unread') else ''}{text}"
        )
    return "\n\n---\n\n".join(blocks)


def summarize_inbox(state: AssistantState) -> AssistantState:
    system_message = """
        You read the user's emails and answer their request in plain text.

        Rules:
        1. If the user asks something specific (dates, deadlines, links, amounts,
           what they need to do), answer that directly from the email text.
           List every date or deadline you find with what it is for.
        2. If they just want a summary, give one short line per email:
           who it's from and what it's about. Then, if any email asks the
           user to do something or reply, say so in one closing line.
        3. Forwarded emails count: read the forwarded part too.
        4. Only use what is in the emails. If the answer really isn't there, say so.
    """
    if len(state["emails"]) >= state.get("max_results", 10):
        system_message += (
            f"\nOnly the newest {len(state['emails'])} were fetched, so there may be"
            " more. Don't state a total count."
        )
    result = get_llm().invoke([
        SystemMessage(content=system_message),
        HumanMessage(content=f"Request: {state['query']}\n\nEmails:\n\n{email_listing(state['emails'])}"),
    ])
    return {"response": str(result.content)}


# Calendar


EVENT_FIELDS = ("summary", "start", "end", "location", "description", "attendees")
CHANGE_FIELDS = ("summary", "start", "end", "location", "description")


def now_line() -> str:
    now = datetime.now().astimezone()
    return (
        f"The current local date and time is {now.strftime('%A %Y-%m-%d %H:%M')} "
        f"(UTC offset {now.strftime('%z')})."
    )


def short_event(event: dict) -> dict:
    start = event.get("start", {})
    end = event.get("end", {})
    return {
        "id": event.get("id", ""),
        "summary": event.get("summary", "(no title)"),
        "start": (start.get("dateTime") or start.get("date", "")) if isinstance(start, dict) else start,
        "end": (end.get("dateTime") or end.get("date", "")) if isinstance(end, dict) else end,
    }


def remember_events(state: AssistantState, events: list[dict]) -> list[dict]:
    # newest mentions first, no duplicates, capped at 20
    fresh = [short_event(event) for event in events]
    ids = {event["id"] for event in fresh}
    older = [event for event in state.get("known_events", []) if event["id"] not in ids]
    return (fresh + older)[:20]


class CalendarDetails(BaseModel):
    action: CalendarAction = Field(
        description=(
            "create to add a new event, list to show existing events, "
            "update to change or move an existing event, delete to cancel or remove one"
        )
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
    system_message = f"""
        You extract calendar actions for LAPA, a personal assistant.
        {now_line()} Resolve relative dates such as "tomorrow" or
        "next Friday" against it.

        Choose the action:
        - create: the user wants to add, schedule or book a new event.
        - list: the user wants to see, check or ask about existing events.
        - update: the user wants to move, rename or change an existing event,
          including one mentioned earlier ("move that meeting to 4pm").
        - delete: the user wants to cancel or remove an existing event.

        Rules:
        1. Write every date and time as ISO 8601 local time without an
           offset, for example 2026-12-15T14:00:00.
        2. For create, leave end empty if the user gave no end or duration.
        3. For list, set time_min and time_max to the window the user asked
           about. If they gave no window, leave both empty.
        4. For update and delete, only the action matters; leave the rest empty.
        5. Never invent attendee email addresses.
        6. Do not create or change any event.
    """

    result = fill(CalendarDetails, system_message, state)

    if result.action == "list":
        return {
            "calendar_action": "list",
            "time_min": result.time_min,
            "time_max": result.time_max,
        }
    if result.action in ("update", "delete"):
        return {"calendar_action": result.action}
    return {
        "calendar_action": "create",
        "event": {field: getattr(result, field) for field in EVENT_FIELDS},
    }


def route_calendar_action(state: AssistantState) -> Literal["create", "list", "change"]:
    action = state.get("calendar_action", "create")
    return "change" if action in ("update", "delete") else action


def confirm_event(state: AssistantState) -> AssistantState:
    draft = {field: state.get("event", {}).get(field, "") for field in EVENT_FIELDS}
    draft["attendees"] = draft["attendees"] or []
    answer = interrupt({"kind": "event", "question": "Create this event?", "draft": draft})
    approved, edits = check_approval(answer, {"y", "yes", "create"})
    edits = {k: v for k, v in edits.items() if k in draft}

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
        "known_events": remember_events(state, [created]),
        "response": f"Event created: {event['summary']}.",
    }


def format_time(value: str) -> str:
    if "T" in value:
        # show in local time whatever offset Google sent
        return datetime.fromisoformat(value).astimezone().strftime("%a %d %b %H:%M")
    try:
        # all-day events only have a date
        return datetime.fromisoformat(value).strftime("%a %d %b") + ", all day"
    except ValueError:
        return value


def plain(text: str) -> str:
    # the model likes markdown, which shows up as ** in a terminal
    return text.replace("**", "").replace("__", "")


def event_line(event: dict) -> str:
    start = event.get("start", {})
    when = start.get("dateTime") or start.get("date", "")
    return f"- {format_time(when)}  {event.get('summary', '(no title)')}"


def list_events(state: AssistantState) -> AssistantState:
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
        "known_events": remember_events(state, events),
        "response": "\n".join(event_line(event) for event in events),
    }


class EventEdit(BaseModel):
    event_id: str = Field(
        default="",
        description="id of the event the user means, copied exactly from the list; empty if none fits",
    )
    summary: str = Field(default="", description="New title, only if the user wants it renamed")
    start: str = Field(default="", description="New start, ISO 8601 local time, only if it moves")
    end: str = Field(default="", description="New end, ISO 8601 local time, only if the user gave one")
    location: str = Field(default="", description="New location, only if changed")
    description: str = Field(default="", description="New notes, only if changed")


def find_event(state: AssistantState) -> AssistantState:
    # candidates = events mentioned earlier + the next 30 days, so "that meeting" resolves
    action = state["calendar_action"]
    try:
        upcoming = Calendar().list_events(
            time_min=datetime.now() - timedelta(days=1),
            time_max=datetime.now() + timedelta(days=30),
            max_results=50,
        )
    except Exception as error:
        return {"response": f"Could not read the calendar: {error}"}

    candidates = list(state.get("known_events", []))
    seen = {event["id"] for event in candidates}
    candidates += [short_event(event) for event in upcoming if event.get("id") not in seen]
    if not candidates:
        return {"response": "I couldn't find any events to change."}

    listing = "\n".join(
        f"{event['id']} | {event['start']} | {event['summary']}" for event in candidates
    )
    system_message = f"""
        The user wants to {action} one calendar event. {now_line()}

        Events, one per line as "id | start | title". Events mentioned earlier
        in the conversation come first, most recent first, so "that meeting"
        or "it" usually means the first one that fits:
        {listing}

        Rules:
        1. Set event_id to the id of the event the user means, copied exactly.
           If none fits, leave it empty. Never guess between two equally good matches.
        2. For an update, fill only the fields that change. Write times as
           ISO 8601 local time without an offset. If the user gives only a new
           time ("move it to 4pm"), keep the event's original date.
           Leave end empty unless the user gave a new end or length.
        3. For a delete, leave every field except event_id empty.
        4. Do not change anything yourself.
    """
    result = fill(EventEdit, system_message, state)

    target = next((event for event in candidates if event["id"] == result.event_id), None)
    if target is None:
        return {"response": f"I couldn't tell which event to {action}. Try naming it or its date."}

    if action == "delete":
        return {"target_event": target, "changes": {}}

    changes = {
        field: getattr(result, field).strip()
        for field in CHANGE_FIELDS
        if getattr(result, field).strip()
    }
    if not changes:
        return {"response": f"I found \"{target['summary']}\" but couldn't tell what to change."}
    return {"target_event": target, "changes": changes}


def route_found(state: AssistantState) -> Literal["confirm", "done"]:
    return "confirm" if state.get("target_event") else "done"


def confirm_change(state: AssistantState) -> AssistantState:
    action = state["calendar_action"]
    target = state["target_event"]
    changes = dict(state.get("changes", {}))
    if action == "delete":
        request = {"kind": "event_delete", "question": "Delete this event?", "event": target}
    else:
        request = {
            "kind": "event_update",
            "question": "Update this event?",
            "event": target,
            "changes": changes,
        }
    answer = interrupt(request)
    approved, edits = check_approval(answer, {"y", "yes"})

    if not approved:
        verb = "deleted" if action == "delete" else "updated"
        return {"approved": False, "response": f"Event not {verb}: cancelled."}
    if action == "update":
        changes.update({k: v for k, v in edits.items() if k in CHANGE_FIELDS})
    return {"approved": True, "changes": changes}


def route_change(state: AssistantState) -> Literal["update", "delete", "cancel"]:
    if not state.get("approved"):
        return "cancel"
    return state["calendar_action"]


def update_event(state: AssistantState) -> AssistantState:
    target = state["target_event"]
    try:
        updated = Calendar().update_event(target["id"], **state["changes"])
    except Exception as error:
        return {"response": f"Event not updated: {error}"}
    brief = short_event(updated)
    return {
        "event_id": updated["id"],
        "event_link": updated.get("htmlLink", ""),
        "known_events": remember_events(state, [updated]),
        "response": f"Event updated: {brief['summary']}, {format_time(brief['start'])}.",
    }


def delete_event(state: AssistantState) -> AssistantState:
    target = state["target_event"]
    try:
        Calendar().delete_event(target["id"])
    except Exception as error:
        return {"response": f"Event not deleted: {error}"}
    known = [event for event in state.get("known_events", []) if event["id"] != target["id"]]
    return {
        "known_events": known,
        "response": f"Event deleted: {target['summary']}.",
    }


# General


def general_response(state: AssistantState) -> AssistantState:
    system_message = f"""
        You are LAPA, a personal assistant in a terminal. {now_line()}
        Reply in plain text: no markdown, tables or LaTeX.
    """
    result = get_llm().invoke([SystemMessage(content=system_message), *conversation(state)])
    return {"response": str(result.content)}


def route_intent(state: AssistantState) -> Intent:
    return state["intent"]


def remember_reply(state: AssistantState) -> AssistantState:
    return {"messages": [AIMessage(content=state.get("response", ""))]}


def build_graph(checkpointer=None):
    workflow = StateGraph(AssistantState)

    # Nodes
    workflow.add_node("classify_intent", classify)
    workflow.add_node("email_details", email_details)
    workflow.add_node("confirm_email", confirm_email)
    workflow.add_node("send_email", send_email)
    workflow.add_node("inbox_details", inbox_details)
    workflow.add_node("read_inbox", read_inbox)
    workflow.add_node("summarize_inbox", summarize_inbox)
    workflow.add_node("calendar_details", calendar_details)
    workflow.add_node("confirm_event", confirm_event)
    workflow.add_node("create_event", create_event)
    workflow.add_node("list_events", list_events)
    workflow.add_node("find_event", find_event)
    workflow.add_node("confirm_change", confirm_change)
    workflow.add_node("update_event", update_event)
    workflow.add_node("delete_event", delete_event)
    workflow.add_node("general_response", general_response)
    workflow.add_node("remember_reply", remember_reply)

    # Edges
    workflow.add_edge(START, "classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "email": "email_details",
            "inbox": "inbox_details",
            "calendar": "calendar_details",
            "general": "general_response",
        },
    )

    workflow.add_edge("email_details", "confirm_email")
    workflow.add_conditional_edges(
        "confirm_email",
        route_confirmation,
        {"send": "send_email", "cancel": "remember_reply"},
    )
    workflow.add_edge("send_email", "remember_reply")

    workflow.add_edge("inbox_details", "read_inbox")
    workflow.add_conditional_edges(
        "read_inbox",
        route_inbox,
        {"summarize": "summarize_inbox", "done": "remember_reply"},
    )
    workflow.add_edge("summarize_inbox", "remember_reply")

    workflow.add_conditional_edges(
        "calendar_details",
        route_calendar_action,
        {"create": "confirm_event", "list": "list_events", "change": "find_event"},
    )
    workflow.add_conditional_edges(
        "confirm_event",
        route_confirmation,
        {"send": "create_event", "cancel": "remember_reply"},
    )
    workflow.add_edge("create_event", "remember_reply")
    workflow.add_edge("list_events", "remember_reply")
    workflow.add_conditional_edges(
        "find_event",
        route_found,
        {"confirm": "confirm_change", "done": "remember_reply"},
    )
    workflow.add_conditional_edges(
        "confirm_change",
        route_change,
        {"update": "update_event", "delete": "delete_event", "cancel": "remember_reply"},
    )
    workflow.add_edge("update_event", "remember_reply")
    workflow.add_edge("delete_event", "remember_reply")

    workflow.add_edge("general_response", "remember_reply")
    workflow.add_edge("remember_reply", END)
    # checkpointer is needed for interrupt() and for memory across turns
    return workflow.compile(checkpointer=checkpointer or InMemorySaver())


def open_memory(path: Path | str = MEMORY_PATH):
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


# in-memory graph for notebooks; chat() uses sqlite
chain = build_graph()


# Terminal chat


def ask_email(draft: dict, read=input) -> dict:
    print("\n--- Draft email ---")
    print(f"From:    {draft['sender'] or '(your Gmail account)'}")
    print(f"To:      {draft['to'] or '(missing)'}")
    print(f"Subject: {draft['subject']}")
    print(f"\n{draft['msg_plain']}\n-------------------")

    answer = {}
    if not draft["to"]:
        answer["to"] = read("To address: ").strip()
    answer["approved"] = read("Send this email? [y/N] ").strip().lower() in {"y", "yes"}
    return answer


def ask_event(draft: dict, read=input) -> dict:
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

    answer = {}
    if not draft["summary"]:
        answer["summary"] = read("Title: ").strip()
    if not draft["start"]:
        answer["start"] = read("Start (YYYY-MM-DDTHH:MM): ").strip()
    answer["approved"] = read("Create this event? [y/N] ").strip().lower() in {"y", "yes"}
    return answer


def ask_change(request: dict, read=input) -> dict:
    event = request["event"]
    print(f"\n--- {'Delete' if request['kind'] == 'event_delete' else 'Update'} event ---")
    print(f"Event: {event['summary']}, {format_time(event['start'])}")
    for field, value in request.get("changes", {}).items():
        shown = format_time(value) if field in ("start", "end") else value
        print(f"  {field}: {shown}")
    print("-----------------")
    return {"approved": read(f"{request['question']} [y/N] ").strip().lower() in {"y", "yes"}}


def ask_user(request: dict, read) -> dict:
    kind = request.get("kind")
    if kind == "event":
        return ask_event(request["draft"], read)
    if kind in ("event_update", "event_delete"):
        return ask_change(request, read)
    return ask_email(request["draft"], read)


def run(
    query: str,
    sender: str = "",
    graph=None,
    thread_id: str | None = None,
    read=input,
) -> AssistantState:
    # reuse graph + thread_id to keep the conversation going
    graph = graph or chain
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    result = graph.invoke(new_turn(query, sender), config)

    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask_user(request, read)), config)

    print(plain(result.get("response", "")))
    return result


QUIT_WORDS = {"quit", "exit", "q", "bye", "/quit", "/exit"}
NEW_WORDS = {"new", "reset", "/new"}

HELP = """Ask in plain English. For example:
  check my unread mail
  any dates in the litcoder email?
  email sam@example.com that the build passed
  what's on my calendar this week?
  add lunch with Sam tomorrow at 1pm, then: move that to 2pm

LAPA always shows you an email or event change and waits for y before doing it.

Commands:
  /help    show this
  /health  check the model, Gmail, Calendar and memory
  /new     start a fresh conversation
  /quit    leave"""


def show_health() -> bool:
    from LAPA.health import run_checks

    results = run_checks()
    for name, ok, detail in results:
        print(f"  {'ok  ' if ok else 'FAIL'}  {name:<9} {detail}")
    return all(ok for _, ok, _ in results)


def chat(
    read=input,
    graph=None,
    thread_id: str | None = None,
    sender: str | None = None,
) -> None:
    if graph is None:
        graph = build_graph(open_memory())
    thread_id = thread_id or config.THREAD_ID
    if sender is None:
        sender = config.GMAIL_SENDER

    print("LAPA is ready. Type /help to see what it can do, /quit to leave.")
    while True:
        try:
            query = read("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in QUIT_WORDS:
            break
        if query.lower() == "/help":
            print(HELP)
            continue
        if query.lower() == "/health":
            show_health()
            continue
        if query.lower() in NEW_WORDS:
            thread_id = f"{config.THREAD_ID}-{uuid.uuid4().hex[:8]}"
            print("Started a fresh conversation.")
            continue
        if query.startswith("/"):
            print(f"Unknown command {query}. Type /help to see the commands.")
            continue
        try:
            run(query, sender=sender, graph=graph, thread_id=thread_id, read=read)
        except KeyboardInterrupt:
            print("\nStopped that request.")
        except UnclearRequest as error:
            print(error)
        except Exception as error:
            # don't let one bad request kill the session
            print(f"Something went wrong: {error}")
    print("Bye.")


if __name__ == "__main__":
    from LAPA.cli import main

    main()
