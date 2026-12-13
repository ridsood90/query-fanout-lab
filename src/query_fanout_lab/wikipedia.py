"""Fetch text from Wikipedia with one API call per query. No API key needed.

Wikimedia's rules for API clients, which this follows:
- a User-Agent that says who you are and how to contact you (a URL or an email),
- at most 3 requests at the same time (this uses 2 by default),
- wait as long as the Retry-After header says after a 429 Too Many Requests.
"""

import asyncio

import httpx

API = "https://en.wikipedia.org/w/api.php"
MAX_WAIT_S = 30.0


def user_agent(contact: str) -> str:
    return f"query-fanout-lab/0.1 ({contact})"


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


def retry_wait(response: httpx.Response, default: float) -> float:
    """Seconds to wait before trying again: the server's Retry-After if it gave one."""
    try:
        return min(max(float(response.headers["Retry-After"]), 0.0), MAX_WAIT_S)
    except (KeyError, ValueError):  # no header, or a date instead of seconds
        return min(default, MAX_WAIT_S)


class WikipediaSource:
    def __init__(self, contact: str | None = None, client: httpx.AsyncClient | None = None,
                 pages: int = 1, max_chars: int = 2500, retries: int = 4,
                 max_concurrent: int = 2, sleep=asyncio.sleep):
        if client is None:
            if not contact:
                raise ValueError("Wikipedia needs a contact (a URL or an email) in the User-Agent")
            client = httpx.AsyncClient(timeout=15, headers={"User-Agent": user_agent(contact)})
        self.client = client
        self.pages = pages
        self.max_chars = max_chars
        self.retries = retries
        self.sleep = sleep
        self.gate = asyncio.Semaphore(max_concurrent)

    async def fetch(self, query: str) -> str:
        params = {
            "action": "query", "format": "json", "redirects": 1,
            "generator": "search", "gsrsearch": query, "gsrlimit": self.pages,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max",
        }
        last_error = None
        async with self.gate:  # also held while waiting, so a 429 slows every worker down
            for attempt in range(self.retries + 1):
                wait = float(2 ** attempt)
                try:
                    response = await self.client.get(API, params=params)
                    response.raise_for_status()
                    return parse_extracts(response.json(), self.pages, self.max_chars)
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    wait = retry_wait(exc.response, wait)
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
                if attempt < self.retries:
                    await self.sleep(wait)
        raise last_error
