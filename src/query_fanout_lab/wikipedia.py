"""Fetch text from Wikipedia with one API call per query. No API key needed."""

import asyncio

import httpx

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "query-fanout-lab/0.1 (personal learning project)"


def parse_extracts(data: dict, pages: int = 1, max_chars: int = 2500) -> str:
    """Turn the API reply into plain text: 'Title: intro' for the best pages, cut to max_chars."""
    found = list(data.get("query", {}).get("pages", {}).values())
    found.sort(key=lambda p: p.get("index", 0))
    per_page = max_chars // max(pages, 1)
    parts = []
    for page in found[:pages]:
        extract = (page.get("extract") or "").strip()
        if extract:
            parts.append(f"{page.get('title', '')}: {extract[:per_page]}")
    return "\n\n".join(parts)


class WikipediaSource:
    def __init__(self, client: httpx.AsyncClient | None = None, pages: int = 1,
                 max_chars: int = 2500, retries: int = 2):
        self.client = client or httpx.AsyncClient(timeout=15, headers={"User-Agent": USER_AGENT})
        self.pages = pages
        self.max_chars = max_chars
        self.retries = retries

    async def fetch(self, query: str) -> str:
        params = {
            "action": "query", "format": "json", "redirects": 1,
            "generator": "search", "gsrsearch": query, "gsrlimit": self.pages,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max",
        }
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                response = await self.client.get(API, params=params)
                response.raise_for_status()
                return parse_extracts(response.json(), self.pages, self.max_chars)
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                await asyncio.sleep(0.5 * (attempt + 1))
        raise last_error
