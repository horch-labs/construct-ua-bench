"""Download the contents of a private Google Drive folder (recursively) into ./bench.

Authentication uses the Drive API with an OAuth "Desktop app" client:

1. In Google Cloud Console enable the Google Drive API, create an OAuth client ID of type
   "Desktop app" and download its JSON.
2. Save it as ./client_secret.json (or pass --client-secret / set GDRIVE_CLIENT_SECRET).
3. The first run opens a browser for consent; the token is cached in ./token.json
   (or --token / GDRIVE_TOKEN) and refreshed automatically afterwards. Use --no-browser on a
   headless machine to get a URL to open elsewhere instead.
   client_secret.json and token.json are gitignored.

The folder tree is mirrored under --out. Regular files are downloaded as-is and skipped on
re-runs when a local copy with the same size (and md5, when Drive reports one) already exists.
Google Docs / Sheets / Slides / Drawings are exported (docx / xlsx / pptx / png); other
Google-native types (forms, sites, ...) are skipped. Shortcuts are followed.

Usage:
    python -m src.download                          # default folder -> ./bench
    python -m src.download --folder <ID or URL> --out bench
"""

import argparse
import hashlib
import io
import os
import re
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from .constants import (BENCH_DIR, GDRIVE_BENCH_FOLDER_ID, GDRIVE_CLIENT_SECRET_PATH,
                     GDRIVE_TOKEN_PATH)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
EXPORTS = {
    "application/vnd.google-apps.document": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
    "application/vnd.google-apps.spreadsheet": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
    "application/vnd.google-apps.presentation": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx"),
    "application/vnd.google-apps.drawing": ("image/png", ".png"),
}
FIELDS = "id, name, mimeType, size, md5Checksum, shortcutDetails"


def folder_id(value: str) -> str:
    """Accept a bare folder id or any drive.google.com folder URL."""
    m = re.search(r"/folders/([\w-]+)", value) or re.search(r"[?&]id=([\w-]+)", value)
    return m.group(1) if m else value


def credentials(client_secret: Path, token: Path, open_browser: bool) -> Credentials:
    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    else:
        if not client_secret.exists():
            raise SystemExit(f"OAuth client secret not found at {client_secret} (see module docstring)")
        flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
        creds = flow.run_local_server(port=0, open_browser=open_browser)
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text(creds.to_json())
    os.chmod(token, 0o600)
    return creds


def safe_name(name: str) -> str:
    return name.replace("/", "_").replace("\0", "").strip() or "_"


def list_children(service, parent: str):
    page_token = None
    while True:
        resp = service.files().list(
            q=f"'{parent}' in parents and trashed = false",
            fields=f"nextPageToken, files({FIELDS})",
            pageSize=1000,
            pageToken=page_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        yield from resp.get("files", [])
        page_token = resp.get("nextPageToken")
        if not page_token:
            return


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def up_to_date(path: Path, item: dict) -> bool:
    if not path.exists() or "size" not in item or path.stat().st_size != int(item["size"]):
        return False
    return "md5Checksum" not in item or md5(path) == item["md5Checksum"]


def fetch_file(request, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    with io.FileIO(tmp, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=16 << 20)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=5)
    tmp.replace(path)


def download_item(service, item: dict, out: Path, stats: dict, seen: set) -> None:
    if item["mimeType"] == SHORTCUT_MIME:
        target = item.get("shortcutDetails", {})
        try:
            resolved = service.files().get(
                fileId=target["targetId"], fields=FIELDS, supportsAllDrives=True).execute()
        except (HttpError, KeyError) as e:
            print(f"  skip shortcut {out / item['name']}: {e}", flush=True)
            stats["failed"] += 1
            return
        resolved["name"] = item["name"]
        item = resolved

    name = safe_name(item["name"])
    mime = item["mimeType"]

    if mime == FOLDER_MIME:
        if item["id"] in seen:  # guard against shortcut cycles
            return
        seen.add(item["id"])
        sub = out / name
        sub.mkdir(parents=True, exist_ok=True)
        for child in list_children(service, item["id"]):
            download_item(service, child, sub, stats, seen)
        return

    if mime in EXPORTS:
        export_mime, ext = EXPORTS[mime]
        path = out / (name if name.endswith(ext) else name + ext)
        request = service.files().export_media(fileId=item["id"], mimeType=export_mime)
    elif mime.startswith("application/vnd.google-apps."):
        print(f"  skip {out / name}: no export for {mime}", flush=True)
        stats["skipped"] += 1
        return
    else:
        path = out / name
        if up_to_date(path, item):
            stats["cached"] += 1
            return
        request = service.files().get_media(fileId=item["id"], supportsAllDrives=True)

    try:
        fetch_file(request, path)
        stats["downloaded"] += 1
        print(f"  {path}", flush=True)
    except HttpError as e:
        stats["failed"] += 1
        print(f"  failed {path}: {e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", default=os.getenv("GDRIVE_FOLDER", GDRIVE_BENCH_FOLDER_ID),
                   help="Drive folder id or URL (default: %(default)s)")
    p.add_argument("--out", type=Path, default=BENCH_DIR)
    p.add_argument("--client-secret", type=Path,
                   default=Path(os.getenv("GDRIVE_CLIENT_SECRET", GDRIVE_CLIENT_SECRET_PATH)))
    p.add_argument("--token", type=Path, default=Path(os.getenv("GDRIVE_TOKEN", GDRIVE_TOKEN_PATH)))
    p.add_argument("--no-browser", action="store_true", help="print the consent URL instead of opening a browser")
    args = p.parse_args()

    creds = credentials(args.client_secret, args.token, open_browser=not args.no_browser)
    service = build("drive", "v3", credentials=creds, cache_discovery=False)

    root = folder_id(args.folder)
    meta = service.files().get(fileId=root, fields="id, name, mimeType", supportsAllDrives=True).execute()
    if meta["mimeType"] != FOLDER_MIME:
        raise SystemExit(f"{root} ({meta['name']}) is not a folder")

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{meta['name']}' -> {args.out}/", flush=True)
    stats = {"downloaded": 0, "cached": 0, "skipped": 0, "failed": 0}
    seen = {root}
    for child in list_children(service, root):
        download_item(service, child, args.out, stats, seen)
    print(", ".join(f"{k}: {v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
