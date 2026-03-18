"""
signals/metaculus.py - Metaculus question fetcher for crowd forecasts.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from config import MarketQuote, cfg
from signals.polymarket import _infer_event_type

logger = logging.getLogger(__name__)


def _extract_metaculus_prob(question: dict) -> Optional[float]:
    for path in (
        ("community_prediction", "full", "q2"),
        ("community_prediction", "q2"),
        ("prediction", "q2"),
    ):
        cursor = question
        try:
            for key in path:
                cursor = cursor[key]
            return round(float(cursor) * 100, 1)
        except Exception:
            continue
    return None


class MetaculusFetcher:
    def __init__(self):
        self.base = cfg.METACULUS_API.rstrip("/")
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            headers={"Accept": "application/json"},
            timeout=aiohttp.ClientTimeout(total=20),
        )
        return self

    async def __aexit__(self, *args):
        if self.session:
            await self.session.close()

    async def fetch_questions(self, limit: int = 100) -> list[MarketQuote]:
        if not self.session:
            raise RuntimeError("Use as async context manager")
        try:
            async with self.session.get(f"{self.base}/questions", params={"limit": limit}) as resp:
                resp.raise_for_status()
                payload = await resp.json()
        except Exception as exc:
            logger.warning("Metaculus API error: %s", exc)
            return []

        questions = payload.get("results", []) if isinstance(payload, dict) else payload
        fetched_at = datetime.now(timezone.utc)
        quotes: list[MarketQuote] = []
        for question in questions or []:
            probability = _extract_metaculus_prob(question)
            if probability is None:
                continue
            title = question.get("title", "") or question.get("question", "")
            category = str(question.get("possibilities", {}).get("type", "")) if isinstance(question.get("possibilities"), dict) else ""
            resolve_time = None
            for field in ("resolve_time", "resolveTime", "close_time", "scheduled_resolve_time"):
                raw = question.get(field)
                if raw:
                    try:
                        resolve_time = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                        break
                    except ValueError:
                        continue
            quotes.append(
                MarketQuote(
                    platform="metaculus",
                    market_id=str(question.get("id", "")),
                    question=title,
                    category=category,
                    event_type=_infer_event_type(category, title),
                    yes_prob=probability,
                    volume_usd=0.0,
                    liquidity_usd=0.0,
                    url=f"https://www.metaculus.com/questions/{question.get('id', '')}/",
                    close_time=resolve_time,
                    snapshot_at=fetched_at,
                    metadata={"num_forecasters": question.get("nr_forecasters", 0)},
                )
            )
        logger.info("Metaculus: fetched %d forecast questions", len(quotes))
        return quotes
