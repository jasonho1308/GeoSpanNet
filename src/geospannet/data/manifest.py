"""Validate file identifiers and split boundaries before opening local media."""
import json
from pathlib import Path
import re


def load_manifest(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a non-empty JSON list")
    seen, creators = set(), {}
    for row in rows:
        vid = row.get("video_id")
        if not isinstance(vid, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", vid) or vid in seen:
            raise ValueError(f"Invalid or duplicate video_id: {vid!r}")
        seen.add(vid)
        split = row.get("split")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Expected train, val or test for {vid}; received {split!r}")
        channel = row.get("channel_id")
        if channel and creators.setdefault(channel, split) != split:
            raise ValueError(f"Creator crosses splits: {channel}")
    return rows
