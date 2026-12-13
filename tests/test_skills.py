# Gmail and Calendar skills against fake Google API objects

from datetime import datetime
from types import SimpleNamespace

import base64

import pytest

from skills.calendar import Calendar
from skills.gmail import Mail, html_to_text, message_text


class Request:
    def __init__(self, result):
        self.result = result

    def execute(self):
        return self.result


class FakeEvents:
    # stands in for service.events(), records calls and returns canned results

    def __init__(self, stored=None):
        self.stored = stored or {}
        self.calls = []

    def insert(self, calendarId, body):
        self.calls.append(("insert", body))
        return Request({**body, "id": "new1"})

    def list(self, **params):
        self.calls.append(("list", params))
        return Request({"items": list(self.stored.values())})

    def get(self, calendarId, eventId):
        self.calls.append(("get", eventId))
        return Request(self.stored[eventId])

    def patch(self, calendarId, eventId, body):
        self.calls.append(("patch", eventId, body))
        return Request({**self.stored[eventId], **body})

    def delete(self, calendarId, eventId):
        self.calls.append(("delete", eventId))
        return Request("")


def make_calendar(stored=None):
    events = FakeEvents(stored)
    service = SimpleNamespace(events=lambda: events)
    return Calendar(service=service), events


MEETING = {
    "id": "m1",
    "summary": "Standup",
    "start": {"dateTime": "2026-12-15T10:00:00+00:00"},
    "end": {"dateTime": "2026-12-15T10:30:00+00:00"},
}


def test_create_defaults_to_one_hour():
    calendar, events = make_calendar()
    created = calendar.create_event("Lunch", "2026-12-15T13:00:00", attendees=["a@b.com"])
    body = events.calls[0][1]
    start = datetime.fromisoformat(body["start"]["dateTime"])
    end = datetime.fromisoformat(body["end"]["dateTime"])
    assert (end - start).total_seconds() == 3600
    assert start.tzinfo is not None
    assert body["attendees"] == [{"email": "a@b.com"}]
    assert created["id"] == "new1"


def test_create_rejects_end_before_start():
    calendar, _ = make_calendar()
    with pytest.raises(ValueError):
        calendar.create_event("x", "2026-12-15T13:00:00", "2026-12-15T12:00:00")


def test_list_expands_recurring_and_sets_window():
    calendar, events = make_calendar({"m1": MEETING})
    assert calendar.list_events("2026-12-15T00:00:00", "2026-12-16T00:00:00") == [MEETING]
    params = events.calls[0][1]
    assert params["singleEvents"] is True
    assert params["orderBy"] == "startTime"
    assert "timeMax" in params


def test_update_keeps_length_when_only_start_moves():
    calendar, events = make_calendar({"m1": MEETING})
    calendar.update_event("m1", start="2026-12-15T16:00:00+00:00")
    _, event_id, body = events.calls[-1]
    start = datetime.fromisoformat(body["start"]["dateTime"])
    end = datetime.fromisoformat(body["end"]["dateTime"])
    assert event_id == "m1"
    assert (end - start).total_seconds() == 30 * 60
    assert start.hour == 16


def test_update_title_only_sends_just_the_title():
    calendar, events = make_calendar({"m1": MEETING})
    calendar.update_event("m1", summary="Daily sync")
    assert events.calls == [("patch", "m1", {"summary": "Daily sync"})]


def test_update_with_nothing_to_change_raises():
    calendar, _ = make_calendar({"m1": MEETING})
    with pytest.raises(ValueError):
        calendar.update_event("m1")


def test_update_rejects_end_before_start():
    calendar, _ = make_calendar({"m1": MEETING})
    with pytest.raises(ValueError):
        calendar.update_event("m1", end="2026-12-15T09:00:00+00:00")


def test_delete_calls_google():
    calendar, events = make_calendar({"m1": MEETING})
    calendar.delete_event("m1")
    assert events.calls == [("delete", "m1")]


# Gmail


class FakeMessages:
    def __init__(self, messages):
        self.messages = {m["id"]: m for m in messages}
        self.calls = []

    def list(self, userId, q, maxResults):
        self.calls.append(("list", q, maxResults))
        return Request({"messages": [{"id": i} for i in self.messages]})

    def get(self, userId, id, format, metadataHeaders=None):
        self.calls.append(("get", id, format))
        return Request(self.messages[id])


def make_mail(messages=(), sent=None):
    resource = FakeMessages(messages)
    service = SimpleNamespace(users=lambda: SimpleNamespace(messages=lambda: resource))
    gmail = SimpleNamespace(service=service, send_message=lambda **kw: sent)
    return Mail(gmail=gmail), resource


def test_send_mail_returns_message():
    mail, _ = make_mail(sent=SimpleNamespace(id="abc"))
    assert mail.send_mail("me@x.com", "you@x.com", "Hi", "Body").id == "abc"


def test_send_mail_without_sender_uses_gmail_account():
    sent = []
    profile = SimpleNamespace(execute=lambda: {"emailAddress": "me@x.com"})
    users = SimpleNamespace(getProfile=lambda userId: profile)
    gmail = SimpleNamespace(
        service=SimpleNamespace(users=lambda: users),
        send_message=lambda **kw: sent.append(kw) or SimpleNamespace(id="abc"),
    )
    Mail(gmail=gmail).send_mail("", "you@x.com", "Hi", "Body")
    assert sent[0]["sender"] == "me@x.com"


def test_send_mail_raises_without_id():
    mail, _ = make_mail(sent=None)
    with pytest.raises(RuntimeError):
        mail.send_mail("me@x.com", "you@x.com", "Hi", "Body")


def test_list_messages_reads_headers_only():
    raw = {
        "id": "1",
        "snippet": "Can you send the report?",
        "labelIds": ["INBOX", "UNREAD"],
        "payload": {"headers": [
            {"name": "From", "value": "Sam <sam@x.com>"},
            {"name": "Subject", "value": "Report"},
            {"name": "Date", "value": "Fri, 11 Dec 2026"},
        ]},
    }
    mail, resource = make_mail([raw])
    result = mail.list_messages(unread_only=True, query="from:sam", max_results=5)
    assert result == [{
        "id": "1",
        "from": "Sam <sam@x.com>",
        "subject": "Report",
        "date": "Fri, 11 Dec 2026",
        "snippet": "Can you send the report?",
        "unread": True,
    }]
    # a search looks through all mail, not just the inbox
    assert resource.calls[0] == ("list", "is:unread from:sam", 5)
    assert resource.calls[1] == ("get", "1", "metadata")


def test_list_messages_empty_inbox():
    mail, resource = make_mail([])
    assert mail.list_messages() == []
    assert resource.calls[0] == ("list", "in:inbox", 10)


def encode(text):
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


FORWARDED_HTML = """
<html><head><style>p { color: red }</style></head><body>
<div>---------- Forwarded message ---------<br>From: VITCC Placement</div>
<p>The Litwork team will be soon (<b>10-12-2026</b>) sharing credentials.</p>
<p>Complete all the Litcoder modules on or before <b>17-01-2027</b>.</p>
<p>Placement registration opens in January, 2027 &amp; is mandatory.</p>
</body></html>
"""

# forwarded mail: outer note, then the forwarded email nested as html only
FORWARDED = {
    "id": "f1",
    "snippet": "---------- Forwarded message --------- From: VITCC Placement",
    "labelIds": ["INBOX"],
    "payload": {
        "mimeType": "multipart/mixed",
        "headers": [
            {"name": "From", "value": "Advait <advait@vit.example>"},
            {"name": "Subject", "value": "Fwd: Litcoder modules"},
            {"name": "Date", "value": "Sat, 12 Dec 2026"},
        ],
        "body": {"size": 0},
        "parts": [
            {
                "mimeType": "multipart/alternative",
                "body": {"size": 0},
                "parts": [
                    {"mimeType": "text/html", "body": {"data": encode(FORWARDED_HTML)}},
                ],
            },
            {"mimeType": "application/pdf", "filename": "notice.pdf", "body": {"attachmentId": "a1"}},
        ],
    },
}


def test_message_text_reads_forwarded_html():
    text = message_text(FORWARDED["payload"])
    assert "10-12-2026" in text and "17-01-2027" in text
    assert "January, 2027 & is mandatory" in text
    assert "color: red" not in text and "<b>" not in text


def test_message_text_prefers_plain():
    payload = {
        "mimeType": "multipart/alternative",
        "parts": [
            {"mimeType": "text/plain", "body": {"data": encode("Due 17-01-2027\r\nThanks")}},
            {"mimeType": "text/html", "body": {"data": encode("<p>html copy</p>")}},
        ],
    }
    assert message_text(payload) == "Due 17-01-2027\nThanks"


def test_message_text_single_part_body():
    assert message_text({"mimeType": "text/plain", "body": {"data": encode("hi there")}}) == "hi there"


def test_html_to_text_keeps_lines():
    assert html_to_text("<p>one</p><p>two&nbsp;three</p>") == "one\n\ntwo three"


def test_list_messages_search_fetches_full_body():
    mail, resource = make_mail([FORWARDED])
    result = mail.list_messages(query="litcoder", max_results=5, with_body=True)
    assert resource.calls[0] == ("list", "litcoder", 5)
    assert resource.calls[1] == ("get", "f1", "full")
    assert result[0]["subject"] == "Fwd: Litcoder modules"
    assert "17-01-2027" in result[0]["body"]


def test_list_messages_body_is_capped():
    raw = {"id": "b", "payload": {"mimeType": "text/plain", "body": {"data": encode("x" * 20000)}}}
    mail, _ = make_mail([raw])
    assert len(mail.list_messages(query="big", with_body=True)[0]["body"]) == 6000


def test_get_messages_reads_full_bodies_by_id():
    mail, resource = make_mail([FORWARDED])
    result = mail.get_messages(["f1"])
    assert resource.calls == [("get", "f1", "full")]
    assert "10-12-2026" in result[0]["body"]
