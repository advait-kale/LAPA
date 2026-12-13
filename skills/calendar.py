from datetime import datetime, timedelta

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from LAPA import config
from skills.google_auth import get_credentials


def as_local_time(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.astimezone()  # naive = local time
    return value


class Calendar:
    def __init__(self, credentials: Credentials | None = None, service=None, calendar_id: str = ""):
        # service can be a fake for tests
        self.service = service or build(
            "calendar", "v3", credentials=credentials or get_credentials(), cache_discovery=False
        )
        self.calendar_id = calendar_id or config.CALENDAR_ID

    def create_event(
        self,
        summary: str,
        start: datetime | str,
        end: datetime | str | None = None,
        description: str = "",
        location: str = "",
        attendees: list[str] | None = None,
    ) -> dict:
        """Defaults to one hour if no end is given."""
        start_dt = as_local_time(start)
        end_dt = as_local_time(end) if end else start_dt + timedelta(hours=1)
        if end_dt <= start_dt:
            raise ValueError("Event end must be after its start.")

        body = {
            "summary": summary,
            "start": {"dateTime": start_dt.isoformat()},
            "end": {"dateTime": end_dt.isoformat()},
        }
        if description:
            body["description"] = description
        if location:
            body["location"] = location
        if attendees:
            body["attendees"] = [{"email": email} for email in attendees]

        event = self.service.events().insert(calendarId=self.calendar_id, body=body).execute()
        if not event or not event.get("id"):
            raise RuntimeError("Calendar didn't return an event id")
        return event

    def list_events(
        self,
        time_min: datetime | str | None = None,
        time_max: datetime | str | None = None,
        max_results: int = 10,
    ) -> list[dict]:
        # singleEvents splits recurring events up so orderBy works
        params = {
            "calendarId": self.calendar_id,
            "timeMin": as_local_time(time_min or datetime.now()).isoformat(),
            "maxResults": max_results,
            "singleEvents": True,
            "orderBy": "startTime",
        }
        if time_max:
            params["timeMax"] = as_local_time(time_max).isoformat()

        return self.service.events().list(**params).execute().get("items", [])

    def get_event(self, event_id: str) -> dict:
        return self.service.events().get(calendarId=self.calendar_id, eventId=event_id).execute()

    def update_event(
        self,
        event_id: str,
        summary: str | None = None,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        description: str | None = None,
        location: str | None = None,
    ) -> dict:
        """Patch only the given fields. Moving just the start keeps the event's length."""
        body = {}
        if summary:
            body["summary"] = summary
        if description:
            body["description"] = description
        if location:
            body["location"] = location

        if start or end:
            current = self.get_event(event_id)
            old_start = as_local_time(current["start"].get("dateTime") or current["start"]["date"])
            old_end = as_local_time(current["end"].get("dateTime") or current["end"]["date"])
            start_dt = as_local_time(start) if start else old_start
            if end:
                end_dt = as_local_time(end)
            elif start:
                end_dt = start_dt + (old_end - old_start)
            else:
                end_dt = old_end
            if end_dt <= start_dt:
                raise ValueError("Event end must be after its start.")
            body["start"] = {"dateTime": start_dt.isoformat()}
            body["end"] = {"dateTime": end_dt.isoformat()}

        if not body:
            raise ValueError("Nothing to change.")

        event = (
            self.service.events()
            .patch(calendarId=self.calendar_id, eventId=event_id, body=body)
            .execute()
        )
        if not event or not event.get("id"):
            raise RuntimeError("Calendar didn't return the updated event")
        return event

    def delete_event(self, event_id: str) -> None:
        self.service.events().delete(calendarId=self.calendar_id, eventId=event_id).execute()
