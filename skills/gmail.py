from google.oauth2.credentials import Credentials
from simplegmail import Gmail

from skills.google_auth import get_credentials


class Mail:
    def __init__(self, credentials: Credentials | None = None):
        # Sign-in happens here, not at import, via the shared google_auth helper.
        self.gmail = Gmail(credentials=credentials or get_credentials())

    def send_mail(
        self,
        sender: str,
        to: str,
        subject: str,
        body: str,
        html: str | None = None,
    ):
        """Send an email and return the sent Message.

        Raises on any failure (for example googleapiclient.errors.HttpError),
        so a normal return means Gmail accepted the message.
        """
        message = self.gmail.send_message(
            sender=sender,
            to=to,
            subject=subject,
            msg_plain=body,
            msg_html=html or f"<p>{body}</p>",
        )
        if message is None or not getattr(message, "id", None):
            raise RuntimeError("Gmail did not return a sent message id.")
        return message
