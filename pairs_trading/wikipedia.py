import time
from pathlib import Path

import pandas as pd
import requests

API = "https://en.wikipedia.org/w/api.php"
TITLE = "List of S&P 500 companies"
USER_AGENT = "pairs-trading-research/0.1 (python-requests)"


class RevisionStore:
    def __init__(self, cache_dir, title=TITLE, session=None, pause=1.0, retries=8):
        self.cache_dir = Path(cache_dir)
        self.text_dir = self.cache_dir / "revisions"
        self.text_dir.mkdir(parents=True, exist_ok=True)
        self.title = title
        self.pause = pause
        self.retries = retries
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _get(self, params: dict) -> dict:
        query = {**params, "format": "json", "formatversion": "2"}
        for attempt in range(self.retries):
            delay = 0.0
            try:
                response = self.session.get(API, params=query, timeout=60)
                if response.status_code == 200:
                    time.sleep(self.pause)
                    return response.json()
                delay = float(response.headers.get("Retry-After") or 0)
            except requests.RequestException:
                pass
            time.sleep(max(delay, self.pause * 2 ** attempt))
        raise RuntimeError(f"Wikipedia request failed after {self.retries} attempts: {params}")

    def revisions(self) -> pd.DataFrame:
        path = self.cache_dir / "revisions.csv"
        if path.exists():
            return pd.read_csv(path, parse_dates=["timestamp"])
        rows, more = [], {}
        while True:
            data = self._get({
                "action": "query",
                "prop": "revisions",
                "titles": self.title,
                "rvprop": "ids|timestamp|size",
                "rvlimit": "max",
                "rvdir": "newer",
                **more,
            })
            rows += data["query"]["pages"][0].get("revisions", [])
            if "continue" not in data:
                break
            more = data["continue"]
        frame = pd.DataFrame(rows)[["revid", "timestamp", "size"]]
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)
        frame = frame.sort_values("timestamp").reset_index(drop=True)
        frame.to_csv(path, index=False)
        return frame

    def _path(self, revid) -> Path:
        return self.text_dir / f"{int(revid)}.wiki"

    def prefetch(self, revids, batch: int = 20) -> None:
        todo = [revid for revid in dict.fromkeys(int(r) for r in revids) if not self._path(revid).exists()]
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            data = self._get({
                "action": "query",
                "prop": "revisions",
                "revids": "|".join(str(revid) for revid in chunk),
                "rvprop": "ids|content",
                "rvslots": "main",
            })
            for page in data["query"].get("pages", []):
                for revision in page.get("revisions", []):
                    text = revision.get("slots", {}).get("main", {}).get("content")
                    if text is not None:
                        self._path(revision["revid"]).write_text(text, encoding="utf-8")

    def content(self, revid) -> str:
        path = self._path(revid)
        if not path.exists():
            self.prefetch([revid])
        return path.read_text(encoding="utf-8") if path.exists() else ""
