"""Google Calendar skill: create and list events on the user's calendar.

Sign-in goes through the shared skills.google_auth helper, so Gmail and
Calendar use the same token.json.
"""

from datetime import datetime, timedelta

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from skills.google_auth import get_credentials


def _as_aware(value: datetime | str) -> datetime:
    """Parse an ISO string if needed and attach the local timezone if missing."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.astimezone()  # treat naive times as local time
    return value


class Calendar:
    def __init__(
        self,
        credentials: Credentials | None = None,
        service=None,
        calendar_id: str = "primary",
    ):
        # Sign-in happens here, not at import. Pass `service` to use a fake in tests.
        self.service = service or build(
            "calendar",
            "v3",
            credentials=credentials or get_credentials(),
            cache_discovery=False,
        )
        self.calendar_id = calendar_id

    def create_event(
        self,
        summary: str,
        start: datetime | str,
        end: datetime | str | None = None,
        description: str = "",
        location: str = "",
        attendees: list[str] | None = None,
    ) -> dict:
        """Create an event and return the event resource Google sends back.

        If no end is given the event lasts one hour. Raises on any failure
        (for example googleapiclient.errors.HttpError), so a normal return
        means Google created the event.
        """
        start_dt = _as_aware(start)
        end_dt = _as_aware(end) if end else start_dt + timedelta(hours=1)
        if end_dt <= start_dt:
            raise ValueError("Event end must be after its start.")

        body: dict = {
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

        event = (
            self.service.events()
            .insert(calendarId=self.calendar_id, body=body)
            .execute()
        )
        if not event or not event.get("id"):
            raise RuntimeError("Google Calendar did not return a created event id.")
        return event

    def list_events(
        self,
        time_min: datetime | str | None = None,
        time_max: datetime | str | None = None,
        max_results: int = 10,
    ) -> list[dict]:
        """Return upcoming events between time_min and time_max, earliest first.

        time_min defaults to now. Recurring events are expanded into single
        occurrences so they sort correctly.
        """
        params: dict = {
            "calendarId": self.calendar_id,
            "timeMin": _as_aware(time_min or datetime.now()).isoformat(),
            "maxResults": max_results,
            "singleEvents": True,
            "orderBy": "startTime",
        }
        if time_max:
            params["timeMax"] = _as_aware(time_max).isoformat()

        result = self.service.events().list(**params).execute()
        return result.get("items", [])
