from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from LAPA import config

TOKEN_PATH = config.TOKEN_PATH
CREDENTIALS_PATH = config.CREDENTIALS_PATH

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.events",
]


def run_consent_flow() -> Credentials:
    if not CREDENTIALS_PATH.exists():
        raise FileNotFoundError(
            f"No credentials.json at {CREDENTIALS_PATH}. "
            "Download the OAuth client file from Google Cloud Console and put it there."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
    return flow.run_local_server(port=0, prompt="consent")


def get_credentials(interactive: bool = True) -> Credentials:
    # Only asks for consent again if there's no token, it's missing a scope, or refresh fails.
    # interactive=False never opens the browser, for health checks
    creds = None
    if TOKEN_PATH.exists():
        # don't pass scopes here, so has_scopes() checks what was actually granted
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH))

    if creds and not creds.has_scopes(SCOPES):
        creds = None

    if creds and not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None
        else:
            creds = None

    if creds is None:
        if not interactive:
            raise RuntimeError("Not signed in to Google yet. Ask LAPA anything about mail or calendar to sign in.")
        creds = run_consent_flow()

    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds
