# every path through the graph, with a fake LLM and fake Google

import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Command

from LAPA.graph import orchestrator as o
from conftest import FakeCalendar, scripted


def intent(name):
    return o.IntentResult(intent=name)


def resume_all(graph, thread, result, *answers):
    # answer each confirm pause in turn, like typing at the prompt
    config = {"configurable": {"thread_id": thread}}
    for answer in answers:
        assert "__interrupt__" in result
        result = graph.invoke(Command(resume=answer), config)
    return result


def start(graph, thread, query, sender=""):
    config = {"configurable": {"thread_id": thread}}
    return graph.invoke(o.new_turn(query, sender), config)


# general


def test_general_question_gets_an_answer(llm, graph):
    llm.answer(intent("general")).reply("Tokyo.")
    result = start(graph, "t", "What's the capital of Japan?")
    assert result["response"] == "Tokyo."
    assert [m.content for m in result["messages"]] == ["What's the capital of Japan?", "Tokyo."]


def test_follow_up_sees_earlier_turns(llm, graph):
    llm.answer(intent("general"), intent("general")).reply("Tokyo.", "About 14 million.")
    start(graph, "t", "What's the capital of Japan?")
    start(graph, "t", "How many people live there?")
    system, *sent = llm.calls[-1][1]
    assert "plain text" in system.content
    assert [m.content for m in sent] == [
        "What's the capital of Japan?", "Tokyo.", "How many people live there?",
    ]


def test_old_style_input_without_messages_still_works(llm, graph):
    llm.answer(intent("general")).reply("Hi.")
    result = graph.invoke({"query": "hello"}, {"configurable": {"thread_id": "t"}})
    assert result["response"] == "Hi."


# email


def draft(to="sam@x.com", sender="me@x.com"):
    return o.EmailDraft(sender=sender, to=to, subject="Build", msg_plain="It passed.", msg_html="<p>It passed.</p>")


def test_email_sent_after_yes(llm, graph, mail):
    llm.answer(intent("email"), draft())
    result = start(graph, "t", "email sam@x.com the build passed", sender="me@x.com")
    assert result["__interrupt__"][0].value["kind"] == "email"
    assert mail.sent == []  # nothing goes out before the yes
    result = resume_all(graph, "t", result, "yes")
    assert result["response"] == "Email sent."
    assert mail.sent[0]["to"] == "sam@x.com"


def test_email_not_sent_on_no(llm, graph, mail):
    llm.answer(intent("email"), draft())
    result = resume_all(graph, "t", start(graph, "t", "email sam", "me@x.com"), "no")
    assert result["response"] == "Email not sent: cancelled."
    assert mail.calls == []


def test_missing_recipient_can_be_filled_at_confirm(llm, graph, mail):
    llm.answer(intent("email"), draft(to=""))
    result = start(graph, "t", "email the build result", "me@x.com")
    result = resume_all(graph, "t", result, {"approved": True, "to": "sam@x.com"})
    assert result["response"] == "Email sent."
    assert mail.sent[0]["to"] == "sam@x.com"


def test_missing_sender_sends_from_gmail_account(llm, graph, mail):
    llm.answer(intent("email"), draft(sender=""))
    result = resume_all(graph, "t", start(graph, "t", "email sam"), True)
    assert result["response"] == "Email sent."
    assert mail.sent[0]["sender"] == ""


def test_missing_recipient_blocks_send(llm, graph, mail):
    llm.answer(intent("email"), draft(to=""))
    result = resume_all(graph, "t", start(graph, "t", "email sam", "me@x.com"), {"approved": True})
    assert result["response"] == "Email not sent: missing to."
    assert mail.calls == []


def test_gmail_error_is_reported(llm, graph, mail):
    mail.fail = RuntimeError("quota")
    llm.answer(intent("email"), draft())
    result = resume_all(graph, "t", start(graph, "t", "email sam", "me@x.com"), "y")
    assert result["response"] == "Email not sent: quota"


# inbox


INBOX = [
    {"id": "1", "from": "Sam", "subject": "Report", "date": "today", "snippet": "Send it?", "unread": True},
    {"id": "2", "from": "Bank", "subject": "Statement", "date": "today", "snippet": "Ready", "unread": False},
]


def test_inbox_is_summarized(llm, graph, mail):
    mail.inbox = INBOX
    llm.answer(intent("inbox"), o.InboxDetails(unread_only=True, query="newer_than:1d", max_results=50))
    llm.reply("Sam wants the report. Bank statement is ready.")
    result = start(graph, "t", "summarize today's unread email")
    assert result["response"] == "Sam wants the report. Bank statement is ready."
    assert mail.calls == [("list", {"unread_only": True, "query": "newer_than:1d", "max_results": 25, "with_body": True})]
    summary_prompt = "\n".join(str(m.content) for m in llm.calls[-1][1])
    assert "Subject: Report" in summary_prompt and "(unread)" in summary_prompt


def test_plain_inbox_check_skips_bodies(llm, graph, mail):
    mail.inbox = INBOX
    llm.answer(intent("inbox"), o.InboxDetails())
    start(graph, "t", "check my inbox")
    assert mail.calls[0][1]["with_body"] is False


def test_question_about_one_email_sees_the_body(llm, graph, mail):
    mail.inbox = [{
        "id": "f1",
        "from": "Advait",
        "subject": "Fwd: Litcoder modules",
        "date": "Sat, 12 Dec 2026",
        "snippet": "---------- Forwarded message ---------",
        "body": "Credentials shared on 10-12-2026.\nComplete modules on or before 17-01-2027.",
        "unread": False,
    }]
    llm.answer(intent("inbox"), o.InboxDetails(query="litcoder", max_results=5))
    llm.reply("Credentials 10-12-2026, modules due 17-01-2027.")
    result = start(graph, "t", "is there any important dates in litcoder mail")
    assert result["response"] == "Credentials 10-12-2026, modules due 17-01-2027."
    assert mail.calls == [("list", {"unread_only": False, "query": "litcoder", "max_results": 5, "with_body": True})]
    prompt = "\n".join(str(m.content) for m in llm.calls[-1][1])
    assert "17-01-2027" in prompt and "is there any important dates" in prompt


def test_long_bodies_are_cut_to_budget():
    emails = [{"from": "a", "subject": "s", "date": "d", "body": "y" * 9000} for _ in range(3)]
    listing = o.email_listing(emails)
    assert listing.count("[cut]") == 3
    assert len(listing) < o.INBOX_BUDGET + 500


LITCODER = {
    "id": "f1",
    "from": "Advait",
    "subject": "Fwd: Litcoder modules",
    "date": "Sat, 12 Dec 2026",
    "snippet": "---------- Forwarded message ---------",
    "body": "Complete modules on or before 17-01-2027.",
    "unread": True,
}


def test_last_mail_reads_the_full_body(llm, graph, mail):
    mail.inbox = [LITCODER]
    llm.answer(intent("inbox"), o.InboxDetails(max_results=1, read_full=True))
    llm.reply("Your last mail is the Litcoder notice.")
    start(graph, "t", "what is my last mail")
    assert mail.calls == [("list", {"unread_only": False, "query": "", "max_results": 1, "with_body": True})]
    assert "17-01-2027" in "\n".join(str(m.content) for m in llm.calls[-1][1])


def test_this_mail_follow_up_rereads_last_email(llm, graph, mail):
    mail.inbox = [LITCODER, INBOX[0]]
    llm.answer(intent("inbox"), o.InboxDetails(max_results=1, read_full=True))
    llm.reply("Your last mail is the Litcoder notice.")
    start(graph, "t", "what is my last mail")

    llm.answer(intent("inbox"), o.InboxDetails(same_emails=True))
    llm.reply("Modules are due 17-01-2027.")
    result = start(graph, "t", "is there any important date in that mail")
    assert result["response"] == "Modules are due 17-01-2027."
    assert mail.calls[-1] == ("get", ["f1"])
    # the inbox prompt names the email being pointed at
    assert "Fwd: Litcoder modules" in llm.prompt_for("InboxDetails")


def test_this_mail_without_history_searches_instead(llm, graph, mail):
    mail.inbox = INBOX
    llm.answer(intent("inbox"), o.InboxDetails(same_emails=True))
    start(graph, "t", "summarize this")
    assert mail.calls[0][0] == "list"


def test_prose_instead_of_tool_call_is_retried(llm, graph, mail):
    mail.inbox = [LITCODER]
    llm.fail_tool_calls = 1
    llm.answer(intent("inbox"), o.InboxDetails(read_full=True, max_results=1))
    llm.reply("done")
    assert start(graph, "t", "summarize this")["response"] == "done"
    assert llm.methods[:2] == ["function_calling", "json_schema"]


def test_two_failed_tool_calls_give_a_plain_message(llm, graph):
    llm.fail_tool_calls = 1
    with pytest.raises(o.UnclearRequest):
        start(graph, "t", "summarize this")


def test_history_is_sent_as_text_with_short_replies():
    state = {
        "query": "summarize this",
        "messages": [
            HumanMessage(content="what is my last mail"),
            AIMessage(content="x" * 2000),
            HumanMessage(content="summarize this"),
        ],
    }
    text = o.history_text(state)
    assert text.startswith("Earlier conversation:\nUser: what is my last mail\nLAPA: xxx")
    assert text.endswith("...\n\nLatest request: summarize this")
    assert len(text) < 800


def test_empty_inbox_skips_summary(llm, graph, mail):
    llm.answer(intent("inbox"), o.InboxDetails(unread_only=True))
    result = start(graph, "t", "any unread mail?")
    assert result["response"] == "No matching unread emails."
    assert not any(kind == "text" for kind, _ in llm.calls)


def test_inbox_error_is_reported(llm, graph, mail):
    mail.fail = RuntimeError("offline")
    llm.answer(intent("inbox"), o.InboxDetails())
    assert start(graph, "t", "check my inbox")["response"] == "Could not read the inbox: offline"


def test_inbox_never_sends_or_asks(llm, graph, mail):
    mail.inbox = INBOX
    llm.answer(intent("inbox"), o.InboxDetails())
    result = start(graph, "t", "check my inbox")
    assert "__interrupt__" not in result
    assert all(kind == "list" for kind, _ in mail.calls)


# calendar


def create_details(**overrides):
    fields = {"action": "create", "summary": "Standup", "start": "2026-12-15T10:00:00"}
    return o.CalendarDetails(**{**fields, **overrides})


def test_event_created_after_yes(llm, graph, calendar):
    llm.answer(intent("calendar"), create_details())
    result = start(graph, "t", "add standup tomorrow 10am")
    assert result["__interrupt__"][0].value["kind"] == "event"
    assert calendar.calls == []
    result = resume_all(graph, "t", result, "y")
    assert result["response"] == "Event created: Standup."
    assert result["known_events"][0]["id"] == "ev1"


def test_event_not_created_on_no(llm, graph, calendar):
    llm.answer(intent("calendar"), create_details())
    result = resume_all(graph, "t", start(graph, "t", "add standup"), "n")
    assert result["response"] == "Event not created: cancelled."
    assert calendar.calls == []


def test_missing_start_blocks_create(llm, graph, calendar):
    llm.answer(intent("calendar"), create_details(start=""))
    result = resume_all(graph, "t", start(graph, "t", "add standup"), {"approved": True})
    assert result["response"] == "Event not created: missing start."


def test_list_events(llm, graph, monkeypatch):
    cal = FakeCalendar([{
        "id": "a", "summary": "Dentist",
        "start": {"date": "2026-12-16"}, "end": {"date": "2026-12-17"},
    }])
    monkeypatch.setattr(o, "Calendar", lambda: cal)
    llm.answer(intent("calendar"), o.CalendarDetails(action="list"))
    result = start(graph, "t", "what's on this week?")
    assert "__interrupt__" not in result
    assert result["response"] == "- Wed 16 Dec, all day  Dentist"
    assert result["known_events"][0]["summary"] == "Dentist"


def test_empty_calendar(llm, graph, calendar):
    llm.answer(intent("calendar"), o.CalendarDetails(action="list"))
    assert start(graph, "t", "what's on?")["response"] == "No events found."


def test_move_that_meeting_uses_memory(llm, graph, calendar):
    # Turn 1: create the event.
    llm.answer(intent("calendar"), create_details())
    resume_all(graph, "t", start(graph, "t", "add standup tomorrow 10am"), "y")

    # Turn 2: "that meeting" should resolve to the event from turn 1.
    llm.answer(
        intent("calendar"),
        o.CalendarDetails(action="update"),
        o.EventEdit(event_id="ev1", start="2026-12-15T16:00:00"),
    )
    result = start(graph, "t", "move that meeting to 4pm")
    request = result["__interrupt__"][0].value
    assert request["kind"] == "event_update"
    assert request["changes"] == {"start": "2026-12-15T16:00:00"}
    assert not any(name == "update" for name, _ in calendar.calls)

    # The classifier saw turn 1, and the event list put the remembered event first.
    classifier_prompt = llm.prompt_for("IntentResult")
    assert "add standup tomorrow 10am" in classifier_prompt
    assert "Event created: Standup." in classifier_prompt
    edit_prompt = llm.prompt_for("EventEdit")
    assert edit_prompt.index("ev1 |") < edit_prompt.index("move that meeting")

    result = resume_all(graph, "t", result, "yes")
    assert ("update", {"event_id": "ev1", "start": "2026-12-15T16:00:00"}) in calendar.calls
    assert result["response"].startswith("Event updated: Standup")


def test_update_declined(llm, graph, calendar):
    calendar.create_event("Standup", "2026-12-15T10:00:00")
    llm.answer(
        intent("calendar"),
        o.CalendarDetails(action="update"),
        o.EventEdit(event_id="ev1", summary="Sync"),
    )
    result = resume_all(graph, "t", start(graph, "t", "rename standup to sync"), "no")
    assert result["response"] == "Event not updated: cancelled."
    assert not any(name == "update" for name, _ in calendar.calls)


def test_update_with_nothing_to_change(llm, graph, calendar):
    calendar.create_event("Standup", "2026-12-15T10:00:00")
    llm.answer(intent("calendar"), o.CalendarDetails(action="update"), o.EventEdit(event_id="ev1"))
    result = start(graph, "t", "change standup")
    assert "__interrupt__" not in result
    assert "couldn't tell what to change" in result["response"]


def test_delete_after_yes(llm, graph, calendar):
    calendar.create_event("Standup", "2026-12-15T10:00:00")
    llm.answer(intent("calendar"), o.CalendarDetails(action="delete"), o.EventEdit(event_id="ev1"))
    result = start(graph, "t", "cancel standup")
    assert result["__interrupt__"][0].value["kind"] == "event_delete"
    assert "ev1" in calendar.events
    result = resume_all(graph, "t", result, "y")
    assert result["response"] == "Event deleted: Standup."
    assert "ev1" not in calendar.events


def test_delete_declined(llm, graph, calendar):
    calendar.create_event("Standup", "2026-12-15T10:00:00")
    llm.answer(intent("calendar"), o.CalendarDetails(action="delete"), o.EventEdit(event_id="ev1"))
    result = resume_all(graph, "t", start(graph, "t", "cancel standup"), False)
    assert result["response"] == "Event not deleted: cancelled."
    assert "ev1" in calendar.events


def test_unknown_event_is_not_touched(llm, graph, calendar):
    calendar.create_event("Standup", "2026-12-15T10:00:00")
    # An id the LLM made up must not reach Google.
    llm.answer(intent("calendar"), o.CalendarDetails(action="delete"), o.EventEdit(event_id="made-up"))
    result = start(graph, "t", "cancel the dentist")
    assert "__interrupt__" not in result
    assert "couldn't tell which event" in result["response"]
    assert not any(name == "delete" for name, _ in calendar.calls)


def test_no_events_to_change(llm, graph, calendar):
    llm.answer(intent("calendar"), o.CalendarDetails(action="delete"))
    assert start(graph, "t", "cancel it")["response"] == "I couldn't find any events to change."


def test_calendar_error_on_change_is_reported(llm, graph, calendar):
    calendar.fail = RuntimeError("offline")
    llm.answer(intent("calendar"), o.CalendarDetails(action="delete"))
    assert start(graph, "t", "cancel it")["response"] == "Could not read the calendar: offline"


# memory and the terminal


def test_memory_survives_restart(llm, tmp_path, calendar):
    path = tmp_path / "memory.sqlite"
    llm.answer(intent("calendar"), create_details())
    first = o.build_graph(o.open_memory(path))
    resume_all(first, "t", start(first, "t", "add standup"), "y")

    # A new graph on the same file, like running main.py again.
    second = o.build_graph(o.open_memory(path))
    state = second.get_state({"configurable": {"thread_id": "t"}}).values
    assert state["known_events"][0]["id"] == "ev1"
    assert [m.content for m in state["messages"]] == ["add standup", "Event created: Standup."]


def test_new_request_replaces_unanswered_confirm(llm, graph, mail):
    llm.answer(intent("email"), draft(), intent("general")).reply("Hi.")
    start(graph, "t", "email sam", "me@x.com")  # left waiting at the confirm
    result = start(graph, "t", "hello")
    assert result["response"] == "Hi."
    assert mail.calls == []


def test_run_answers_confirm_from_terminal(llm, graph, calendar, capsys):
    llm.answer(intent("calendar"), create_details())
    result = o.run("add standup", graph=graph, thread_id="t", read=scripted("y"))
    assert result["response"] == "Event created: Standup."
    assert "--- New event ---" in capsys.readouterr().out


def test_chat_loop_handles_several_requests(llm, graph, calendar, capsys):
    llm.answer(intent("general"), intent("calendar"), create_details()).reply("Tokyo.")
    o.chat(
        read=scripted("capital of Japan?", "", "add standup", "n", "quit"),
        graph=graph,
        thread_id="t",
        sender="",
    )
    out = capsys.readouterr().out
    assert "Tokyo." in out
    assert "Event not created: cancelled." in out
    assert out.rstrip().endswith("Bye.")
    assert calendar.calls == []


def test_chat_survives_a_failed_request(llm, graph, capsys):
    # No CalendarDetails queued, so the first request fails inside the graph.
    llm.answer(intent("calendar"), intent("general")).reply("still here")
    o.chat(read=scripted("boom", "hello", "exit"), graph=graph, thread_id="t", sender="")
    out = capsys.readouterr().out
    assert "I couldn't work out that request" in out
    assert "still here" in out


def test_chat_shows_other_errors(llm, graph, capsys, monkeypatch):
    def broken(state):
        raise ValueError("disk full")
    monkeypatch.setattr(o, "classify_intent", broken)
    o.chat(read=scripted("hi", "exit"), graph=o.build_graph(), thread_id="t", sender="")
    assert "Something went wrong: disk full" in capsys.readouterr().out


def test_chat_new_starts_fresh_thread(llm, graph, capsys):
    llm.answer(intent("general"), intent("general")).reply("A", "B")
    o.chat(read=scripted("one", "new", "two"), graph=graph, thread_id="t", sender="")
    assert [m.content for m in llm.calls[-1][1][1:]] == ["two"]
    assert "Started a fresh conversation." in capsys.readouterr().out


def test_all_day_events_show_a_readable_date():
    assert o.format_time("2026-12-09") == "Wed 09 Dec, all day"
    assert o.format_time("") == ""


def test_markdown_bold_is_dropped_in_terminal(llm, graph, capsys):
    llm.answer(intent("general")).reply("**From:** Sam")
    o.run("who wrote?", graph=graph, thread_id="t")
    assert capsys.readouterr().out.strip() == "From: Sam"
