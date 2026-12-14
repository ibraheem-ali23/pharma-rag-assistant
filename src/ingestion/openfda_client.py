"""Polite openFDA drug-label client: rate limiting, retries with backoff, on-disk cache."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
RX = "HUMAN PRESCRIPTION DRUG"
OTC = "HUMAN OTC DRUG"


class OpenFDAClient:
    def __init__(
        self,
        cache_dir: Path,
        api_key: str | None = None,
        min_interval_s: float = 0.35,  # < 240 req/min anonymous limit
        max_retries: int = 4,
        timeout_s: float = 45.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_request = 0.0
        self._http = httpx.Client(timeout=timeout_s, headers={"User-Agent": "PharmaLens/0.1 (research)"})

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OpenFDAClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def build_search(generic_query: str, product_type: str | None = None) -> str:
        search = f'openfda.generic_name:"{generic_query}"'
        if product_type:
            search += f'+AND+openfda.product_type:"{product_type}"'
        return search

    def search_labels(self, generic_query: str, product_type: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Return label records matching a generic name (empty list when none exist)."""
        search = self.build_search(generic_query, product_type)
        # openFDA expects '+' as the term separator, so it must not be percent-encoded.
        url = f"{OPENFDA_LABEL_URL}?search={quote(search, safe=':+\"')}&limit={limit}"
        if self.api_key:
            url += f"&api_key={quote(self.api_key)}"

        cache_file = self.cache_dir / f"{hashlib.sha1(search.encode() + str(limit).encode()).hexdigest()[:16]}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        payload = self._get_with_retries(url)
        results: list[dict[str, Any]] = payload.get("results", []) if payload else []
        cache_file.write_text(json.dumps(results), encoding="utf-8")
        return results

    def _get_with_retries(self, url: str) -> dict[str, Any] | None:
        for attempt in range(1, self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self._http.get(url)
            except httpx.HTTPError as exc:
                log.warning("openFDA network error (attempt %d): %s", attempt, exc)
                time.sleep(2**attempt)
                continue
            if resp.status_code == 404:  # openFDA returns 404 for "no matches"
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                backoff = 2**attempt
                log.warning("openFDA %d, retrying in %ss", resp.status_code, backoff)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"openFDA request failed after {self.max_retries} attempts: {url}")
