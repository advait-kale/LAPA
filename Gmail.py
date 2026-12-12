from googleapiclient.discovery import build

from skills.google_auth import get_credentials


def main():
    creds = get_credentials()

    gmail = build("gmail", "v1", credentials=creds)
    result = gmail.users().labels().list(userId="me").execute()

    for label in result.get("labels", []):
        print(label["name"])


if __name__ == "__main__":
    main()
