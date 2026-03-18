"""
signals/manifold.py - Manifold public market fetcher.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from config import MarketQuote, cfg
from signals.polymarket import _infer_event_type

logger = logging.getLogger(__name__)


class ManifoldFetcher:
    def __init__(self):
        self.base = cfg.MANIFOLD_API.rstrip("/")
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

    async def fetch_markets(self, limit: int = 100) -> list[MarketQuote]:
        if not self.session:
            raise RuntimeError("Use as async context manager")
        try:
            async with self.session.get(f"{self.base}/markets", params={"limit": limit}) as resp:
                resp.raise_for_status()
                markets = await resp.json()
        except Exception as exc:
            logger.warning("Manifold API error: %s", exc)
            return []

        fetched_at = datetime.now(timezone.utc)
        quotes: list[MarketQuote] = []
        for market in markets or []:
            if market.get("outcomeType") != "BINARY":
                continue
            probability = market.get("probability")
            if probability is None:
                continue
            close_time = None
            close_ms = market.get("closeTime")
            if close_ms:
                try:
                    close_time = datetime.fromtimestamp(float(close_ms) / 1000, tz=timezone.utc)
                except Exception:
                    close_time = None
            volume = float(market.get("volume", 0) or 0)
            liquidity = float(market.get("totalLiquidity", 0) or 0)
            question = market.get("question", "")
            category = market.get("groupSlugs", [""])[0] if market.get("groupSlugs") else ""
            quotes.append(
                MarketQuote(
                    platform="manifold",
                    market_id=str(market.get("id", "")),
                    question=question,
                    category=category,
                    event_type=_infer_event_type(category, question),
                    yes_prob=round(float(probability) * 100, 1),
                    volume_usd=volume,
                    liquidity_usd=liquidity,
                    url=f"https://manifold.markets/{market.get('creatorUsername', '')}/{market.get('slug', market.get('id', ''))}",
                    close_time=close_time,
                    snapshot_at=fetched_at,
                    metadata={"creator": market.get("creatorUsername", ""), "group_slugs": market.get("groupSlugs", [])},
                )
            )
        logger.info("Manifold: fetched %d binary markets", len(quotes))
        return quotes
