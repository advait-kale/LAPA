# fakes for the LLM and Google so tests run offline with no keys

from collections import defaultdict, deque
from types import SimpleNamespace

import pytest
from langchain.messages import AIMessage

from LAPA.graph import orchestrator


class FakeLLM:
    # stands in for ChatGroq
    # answer(...) queues structured results by class, reply(...) queues plain text

    def __init__(self):
        self.structured = defaultdict(deque)
        self.replies = deque()
        self.calls = []
        self.methods = []
        self.fail_tool_calls = 0

    def answer(self, *results):
        for result in results:
            self.structured[type(result)].append(result)
        return self

    def reply(self, *texts):
        self.replies.extend(texts)
        return self

    def with_structured_output(self, schema, method="function_calling"):
        llm = self
        llm.methods.append(method)

        class Structured:
            def invoke(self, messages):
                llm.calls.append((schema.__name__, messages))
                if method == "function_calling" and llm.fail_tool_calls:
                    # like Groq's 400 tool_use_failed when the model answers in prose
                    llm.fail_tool_calls -= 1
                    raise RuntimeError("Error code: 400 - tool_use_failed")
                if not llm.structured[schema]:
                    raise AssertionError(f"No fake answer queued for {schema.__name__}")
                return llm.structured[schema].popleft()

        return Structured()

    def invoke(self, messages):
        self.calls.append(("text", messages))
        return AIMessage(content=self.replies.popleft() if self.replies else "ok")

    def prompt_for(self, name, index=-1):
        # all the text sent for one schema call, joined
        calls = [messages for schema, messages in self.calls if schema == name]
        return "\n".join(str(m.content) for m in calls[index])


class FakeCalendar:
    # keeps events in a dict shaped like Google's responses

    def __init__(self, events=None):
        self.events = {event["id"]: event for event in (events or [])}
        self.calls = []
        self.fail = None

    def _check(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if self.fail:
            raise self.fail

    def create_event(self, summary, start, end=None, **kwargs):
        self._check("create", summary=summary, start=start, end=end, **kwargs)
        event_id = f"ev{len(self.events) + 1}"
        event = {
            "id": event_id,
            "summary": summary,
            "start": {"dateTime": start + "+00:00"},
            "end": {"dateTime": (end or start) + "+00:00"},
            "htmlLink": f"https://calendar.example/{event_id}",
        }
        self.events[event_id] = event
        return event

    def list_events(self, time_min=None, time_max=None, max_results=10):
        self._check("list", time_min=time_min, time_max=time_max, max_results=max_results)
        return list(self.events.values())[:max_results]

    def update_event(self, event_id, **changes):
        self._check("update", event_id=event_id, **changes)
        event = self.events[event_id]
        if "summary" in changes:
            event["summary"] = changes["summary"]
        if "start" in changes:
            event["start"] = {"dateTime": changes["start"] + "+00:00"}
        return event

    def delete_event(self, event_id):
        self._check("delete", event_id=event_id)
        del self.events[event_id]


class FakeMail:
    def __init__(self, inbox=None):
        self.inbox = inbox or []
        self.sent = []
        self.calls = []
        self.fail = None

    def send_mail(self, **kwargs):
        self.calls.append(("send", kwargs))
        if self.fail:
            raise self.fail
        self.sent.append(kwargs)
        return SimpleNamespace(id=f"msg{len(self.sent)}")

    def list_messages(self, **kwargs):
        self.calls.append(("list", kwargs))
        if self.fail:
            raise self.fail
        return self.inbox[:kwargs.get("max_results", 10)]

    def get_messages(self, ids):
        self.calls.append(("get", ids))
        return [mail for mail in self.inbox if mail["id"] in ids]


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(orchestrator, "_llm", fake)
    return fake


@pytest.fixture
def calendar(monkeypatch):
    fake = FakeCalendar()
    monkeypatch.setattr(orchestrator, "Calendar", lambda: fake)
    return fake


@pytest.fixture
def mail(monkeypatch):
    fake = FakeMail()
    monkeypatch.setattr(orchestrator, "Mail", lambda: fake)
    return fake


@pytest.fixture
def graph():
    # fresh in-memory graph per test so threads don't leak
    return orchestrator.build_graph()


def scripted(*answers):
    # fake input() that returns these answers in order
    queue = deque(answers)

    def read(prompt=""):
        if not queue:
            raise EOFError
        return queue.popleft()

    return read
