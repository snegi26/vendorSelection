"""Download the official sanctions lists into a folder.

    python -m vendor_screening.evidence.sanctions_download --folder data/sanctions

Run it at least daily: a list not checked within 24 hours sends every vendor to review. Each file is
parsed before it replaces the previous one. If a source fails, its previous file stays and simply
gets older. The exit code is 1 if any source failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from vendor_screening.evidence.sanctions_lists import (
    MANIFEST,
    SOURCES,
    ListSource,
    SanctionsDataError,
    parse_source,
    read_manifest,
)

MAX_BYTES = 300 * 1024 * 1024
# Lists rarely shrink. A sudden drop is more likely a broken file than many removals.
MAX_DROP = 0.10
ATTEMPTS = 3


def _fetch(client: httpx.Client, url: str) -> bytes:
    """Download a file, trying again after a timeout, a dropped connection or a server error."""
    for attempt in range(1, ATTEMPTS):
        try:
            return _fetch_once(client, url)
        except httpx.TransportError:
            pass
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500:
                raise
        time.sleep(5 * attempt)
    return _fetch_once(client, url)


def _fetch_once(client: httpx.Client, url: str) -> bytes:
    content = bytearray()
    with client.stream("GET", url) as response:
        if any(hop.url.scheme != "https" for hop in (*response.history, response)):
            raise SanctionsDataError("The publisher redirected to an address without HTTPS.")
        response.raise_for_status()
        for chunk in response.iter_bytes():
            content += chunk
            if len(content) > MAX_BYTES:
                raise SanctionsDataError(f"The file is larger than {MAX_BYTES} bytes.")
    return bytes(content)


def _write_atomically(path: Path, content: bytes) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _update_source(
    client: httpx.Client,
    folder: Path,
    source: ListSource,
    url: str,
    previous: dict[str, Any] | None,
    accept_drop: bool,
) -> dict[str, Any]:
    content = _fetch(client, url)
    parsed = parse_source(source, content)
    count = len(parsed.entries)
    before = int(previous["entries"]) if previous else 0
    if count < before * (1 - MAX_DROP) and not accept_drop:
        raise SanctionsDataError(
            f"The list fell from {before} to {count} entries. Check it with the publisher, then "
            "run again with --accept-drop."
        )
    digest = hashlib.sha256(content).hexdigest()
    # A new name per version, so a service reading the old file is never disturbed.
    path = f"{source.source_id}.{digest[:12]}.xml"
    _write_atomically(folder / path, content)
    return {
        "path": path,
        "sha256": digest,
        "checked_at": datetime.now(UTC).isoformat(),
        "entries": count,
        "skipped_ships_and_aircraft": parsed.skipped,
        "unreadable": parsed.unreadable,
        "url": url,
    }


def update_folder(
    folder: Path,
    client: httpx.Client,
    *,
    urls: dict[str, str] | None = None,
    accept_drop: bool = False,
) -> dict[str, str]:
    """Update every source. Returns what went wrong, by source id."""
    folder.mkdir(parents=True, exist_ok=True)
    old: dict[str, Any] = {}
    if (folder / MANIFEST).exists():
        manifest = read_manifest(folder)
        if manifest.get("sample") is not False:
            raise SanctionsDataError(f"{folder} holds sample data. Use another folder.")
        old = manifest["files"]

    files, problems = dict(old), {}
    for source in SOURCES:
        url = (urls or {}).get(source.source_id, source.url)
        try:
            files[source.source_id] = _update_source(
                client, folder, source, url, old.get(source.source_id), accept_drop
            )
        except (httpx.HTTPError, SanctionsDataError) as exc:
            problems[source.source_id] = str(exc) or type(exc).__name__
    if len(problems) < len(SOURCES):
        content = json.dumps({"sample": False, "files": files}, indent=2, sort_keys=True)
        _write_atomically(folder / MANIFEST, content.encode())

    # Keep this version and the one before it, which a running service may still be reading.
    keep = {record["path"] for record in (*old.values(), *files.values())}
    for source in SOURCES:
        for path in folder.glob(f"{source.source_id}.*.xml"):
            if path.name not in keep:
                path.unlink(missing_ok=True)
    return problems


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the official sanctions lists.")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        metavar="SOURCE=URL",
        help=f"use another address; sources: {', '.join(s.source_id for s in SOURCES)}",
    )
    parser.add_argument(
        "--accept-drop", action="store_true", help="allow a list to shrink by more than 10%%"
    )
    options = parser.parse_args(arguments)
    urls = dict(item.split("=", 1) for item in options.url if "=" in item)
    known = {s.source_id for s in SOURCES}
    if len(urls) != len(options.url) or not urls.keys() <= known:
        parser.error("--url must be SOURCE=URL with a known source")

    with httpx.Client(timeout=60, follow_redirects=True) as client:
        try:
            problems = update_folder(
                options.folder, client, urls=urls, accept_drop=options.accept_drop
            )
        except SanctionsDataError as exc:
            print(f"Nothing updated: {exc}")
            return 1
    files = read_manifest(options.folder)["files"] if len(problems) < len(SOURCES) else {}
    for source in SOURCES:
        if source.source_id in problems:
            print(f"{source.source_id}: FAILED, nothing replaced. {problems[source.source_id]}")
        else:
            record = files[source.source_id]
            print(
                f"{source.source_id}: {record['entries']} companies and people, "
                f"{record['skipped_ships_and_aircraft']} ships and aircraft left out, "
                f"{record['unreadable']} unreadable"
            )
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
