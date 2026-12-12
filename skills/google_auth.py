from pathlib import Path
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_PATH = PROJECT_ROOT / "token.json"
CREDENTIALS_PATH = PROJECT_ROOT / "credentials.json"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.events",
]


def _run_consent_flow() -> Credentials:
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
    return flow.run_local_server(port=0, prompt="consent")


def get_credentials() -> Credentials:
    """Return valid credentials covering every scope in SCOPES.

    Re-prompts only when there is no token, the token is missing a scope
    (e.g. an old token from before scopes were unified), or refresh fails.
    """
    creds = None
    if TOKEN_PATH.exists():
        # Load without forcing scopes so has_scopes() reflects what was granted.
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
        creds = _run_consent_flow()

    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds
