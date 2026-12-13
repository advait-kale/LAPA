import base64
import re
from html import escape
from html.parser import HTMLParser

from google.oauth2.credentials import Credentials
from simplegmail import Gmail

from skills.google_auth import get_credentials


def get_header(headers: list[dict], name: str) -> str:
    for header in headers:
        if header.get("name", "").lower() == name.lower():
            return header.get("value", "")
    return ""


def to_html(text: str) -> str:
    return "<p>" + escape(text).replace("\n", "<br>\n") + "</p>"


# Reading bodies


BODY_LIMIT = 6000


class TextOnly(HTMLParser):
    # keeps the visible text of an html email
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self.skip += 1
        if tag in ("br", "p", "div", "tr", "li", "h1", "h2", "h3", "table", "blockquote"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head") and self.skip:
            self.skip -= 1
        if tag in ("p", "div", "tr", "li", "h1", "h2", "h3", "table", "blockquote"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = TextOnly()
    parser.feed(html)
    parser.close()
    return tidy("".join(parser.parts))


def tidy(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r", "").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def collect_parts(part: dict, plain: list[str], html: list[str]):
    # walks nested multiparts, forwarded emails included
    mime = part.get("mimeType", "")
    data = part.get("body", {}).get("data")
    if data and mime == "text/plain":
        plain.append(decode(data))
    elif data and mime == "text/html":
        html.append(decode(data))
    for child in part.get("parts", []):
        collect_parts(child, plain, html)


def message_text(payload: dict) -> str:
    plain, html = [], []
    collect_parts(payload, plain, html)
    if any(text.strip() for text in plain):
        return tidy("\n\n".join(plain))
    return html_to_text("\n".join(html))


class Mail:
    def __init__(self, credentials: Credentials | None = None, gmail=None):
        # gmail can be a fake for tests
        self.gmail = gmail or Gmail(credentials=credentials or get_credentials())

    def my_address(self) -> str:
        return self.gmail.service.users().getProfile(userId="me").execute()["emailAddress"]

    def send_mail(self, sender: str, to: str, subject: str, body: str, html: str | None = None):
        message = self.gmail.send_message(
            sender=sender or self.my_address(),
            to=to,
            subject=subject,
            msg_plain=body,
            msg_html=html or to_html(body),
        )
        if message is None or not getattr(message, "id", None):
            raise RuntimeError("Gmail didn't return a message id")
        return message

    def list_messages(self, unread_only: bool = False, query: str = "", max_results: int = 10, with_body: bool = False) -> list[dict]:
        """Newest matching messages. Adds the full text as "body" when with_body is set."""
        # a plain check stays in the inbox, a search looks through all mail
        terms = [] if query else ["in:inbox"]
        if unread_only:
            terms.append("is:unread")
        if query:
            terms.append(query)

        messages = self.gmail.service.users().messages()
        found = messages.list(userId="me", q=" ".join(terms), maxResults=max_results).execute()
        return [self.read_message(ref["id"], with_body) for ref in found.get("messages", [])]

    def get_messages(self, ids: list[str]) -> list[dict]:
        """Full messages by id, e.g. the ones talked about last turn."""
        return [self.read_message(message_id, True) for message_id in ids]

    def read_message(self, message_id: str, with_body: bool = False) -> dict:
        messages = self.gmail.service.users().messages()
        if with_body:
            msg = messages.get(userId="me", id=message_id, format="full").execute()
        else:
            msg = messages.get(
                userId="me",
                id=message_id,
                format="metadata",
                metadataHeaders=["From", "Subject", "Date"],
            ).execute()
        headers = msg.get("payload", {}).get("headers", [])
        mail = {
            "id": msg["id"],
            "from": get_header(headers, "From"),
            "subject": get_header(headers, "Subject") or "(no subject)",
            "date": get_header(headers, "Date"),
            "snippet": msg.get("snippet", ""),
            "unread": "UNREAD" in msg.get("labelIds", []),
        }
        if with_body:
            mail["body"] = message_text(msg.get("payload", {}))[:BODY_LIMIT]
        return mail
