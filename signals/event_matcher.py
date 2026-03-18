"""
signals/event_matcher.py - Rule-based candidate matcher with LLM verification.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime

from openai import AsyncOpenAI

from config import MarketQuote, MatchedEvent, cfg

logger = logging.getLogger(__name__)

_llm = AsyncOpenAI(api_key=cfg.LLM_API_KEY, base_url=cfg.LLM_BASE_URL)

STOPWORDS = {
    "will", "the", "a", "an", "in", "of", "to", "and", "or", "is", "are", "be",
    "by", "for", "on", "at", "this", "that", "with", "from", "its", "who", "what",
    "when", "where", "how", "yes", "no", "wins", "winner",
}

VERIFY_PROMPT = """\
You are matching prediction market questions across platforms.
Decide whether these two questions resolve to the exact same real-world event.
Be strict about resolution criteria, close dates, and event identity.

Return ONLY valid JSON:
{"same_event": true|false, "reason": "<20 words max>"}
"""


def _tokenize(text: str) -> set[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return {token for token in clean.split() if len(token) > 2 and token not in STOPWORDS}


def _date_distance_days(left: datetime | None, right: datetime | None) -> int | None:
    if left is None or right is None:
        return None
    return abs((left - right).days)


class EventMatcher:
    def __init__(self):
        self._cache: dict[tuple[str, str], tuple[bool, str]] = {}

    async def match_quotes(
        self,
        primary_quotes: list[MarketQuote],
        candidate_quotes: list[MarketQuote],
        max_candidates_per_quote: int = 3,
    ) -> list[MatchedEvent]:
        matches: list[MatchedEvent] = []
        for primary in primary_quotes:
            candidates = self._find_candidates(primary, candidate_quotes)[:max_candidates_per_quote]
            verified: list[tuple[MarketQuote, str]] = []
            for candidate in candidates:
                same_event, reason = await self._verify_pair(primary, candidate)
                if same_event:
                    verified.append((candidate, reason))
            if verified:
                matches.append(
                    MatchedEvent(
                        canonical_id=f"{primary.platform}:{primary.market_id}",
                        title=primary.question,
                        event_type=primary.event_type,
                        category=primary.category,
                        primary=primary,
                        related_quotes=[candidate for candidate, _ in verified],
                        rationale=" | ".join(reason for _, reason in verified[:2]),
                    )
                )
        return matches

    def _find_candidates(self, primary: MarketQuote, candidate_quotes: list[MarketQuote]) -> list[MarketQuote]:
        primary_tokens = _tokenize(primary.question)
        ranked: list[tuple[tuple[int, float], MarketQuote]] = []
        for candidate in candidate_quotes:
            if candidate.platform == primary.platform:
                continue
            overlap = len(primary_tokens & _tokenize(candidate.question))
            if overlap < cfg.MATCH_MIN_KEYWORD_OVERLAP:
                continue
            if primary.event_type != candidate.event_type and primary.event_type != "generic" and candidate.event_type != "generic":
                continue
            days = _date_distance_days(primary.close_time, candidate.close_time)
            if days is not None and days > cfg.MATCH_DATE_TOLERANCE_DAYS:
                continue
            ranked.append(((overlap, candidate.volume_usd + candidate.liquidity_usd), candidate))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [candidate for _, candidate in ranked]

    async def _verify_pair(self, primary: MarketQuote, candidate: MarketQuote) -> tuple[bool, str]:
        cache_key = (f"{primary.platform}:{primary.market_id}", f"{candidate.platform}:{candidate.market_id}")
        if cache_key in self._cache:
            return self._cache[cache_key]
        prompt = (
            f"Question A ({primary.platform}): {primary.question}\n"
            f"Close A: {primary.close_time.isoformat() if primary.close_time else 'unknown'}\n"
            f"Question B ({candidate.platform}): {candidate.question}\n"
            f"Close B: {candidate.close_time.isoformat() if candidate.close_time else 'unknown'}\n"
        )
        try:
            resp = await _llm.chat.completions.create(
                model=cfg.LLM_MODEL,
                messages=[
                    {"role": "system", "content": VERIFY_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=80,
            )
            data = json.loads(resp.choices[0].message.content.strip())
            result = (bool(data.get("same_event", False)), data.get("reason", ""))
        except Exception as exc:
            logger.debug("Event matcher LLM failed: %s", exc)
            result = (False, "verification unavailable")
        self._cache[cache_key] = result
        return result
