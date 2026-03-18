"""
signals/polymarket.py - Polymarket data fetcher and mispricing detector.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from config import cfg, PolymarketEvent, AlphaSignal, SimulationResult, SignalType, SignalStrength

logger = logging.getLogger(__name__)


def _coerce_outcome_labels(raw_outcomes) -> list[str]:
    labels: list[str] = []
    for outcome in raw_outcomes or []:
        if isinstance(outcome, str):
            labels.append(outcome.strip())
        elif isinstance(outcome, dict):
            labels.append(str(outcome.get("name") or outcome.get("outcome") or outcome.get("label") or "").strip())
        else:
            labels.append(str(outcome).strip())
    return labels


def _extract_yes_probability(market: dict) -> float:
    prices_raw = market.get("outcomePrices", []) or []
    try:
        prices = [float(price) for price in prices_raw]
    except (TypeError, ValueError):
        return 50.0

    labels = _coerce_outcome_labels(market.get("outcomes", []))
    yes_index = next((idx for idx, label in enumerate(labels) if label.lower() == "yes"), None)
    if yes_index is None:
        yes_index = next((idx for idx, label in enumerate(labels) if "yes" in label.lower()), None)

    if yes_index is not None and yes_index < len(prices):
        return round(prices[yes_index] * 100, 1)

    if len(prices) == 2:
        question = str(market.get("question", "")).strip().lower()
        if question.startswith("will ") or question.startswith("is ") or question.startswith("does "):
            return round(prices[0] * 100, 1)
    return 50.0


def _parse_yes_outcome(labels: list[str], values: list) -> Optional[bool]:
    yes_index = next((idx for idx, label in enumerate(labels) if label.lower() == "yes"), None)
    if yes_index is None:
        yes_index = next((idx for idx, label in enumerate(labels) if "yes" in label.lower()), None)
    if yes_index is None or yes_index >= len(values):
        return None
    value = values[yes_index]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value >= 0.999:
            return True
        if value <= 0.001:
            return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"yes", "true", "1"}:
            return True
        if text in {"no", "false", "0"}:
            return False
        try:
            num = float(text)
            if num >= 0.999:
                return True
            if num <= 0.001:
                return False
        except ValueError:
            return None
    return None


def _extract_resolution(market: dict) -> dict:
    labels = _coerce_outcome_labels(market.get("outcomes", []))
    prices_raw = market.get("outcomePrices", []) or []
    try:
        prices = [float(price) for price in prices_raw]
    except (TypeError, ValueError):
        prices = []

    resolved = bool(
        market.get("resolved")
        or market.get("closed")
        or market.get("archived")
        or market.get("isResolved")
        or market.get("isClosed")
    )

    outcome_yes = None
    candidate = market.get("resolvedOutcome") or market.get("resolution") or market.get("winner") or market.get("winningOutcome")
    if isinstance(candidate, str):
        text = candidate.strip().lower()
        if text in {"yes", "true", "1"}:
            outcome_yes = True
        elif text in {"no", "false", "0"}:
            outcome_yes = False

    if outcome_yes is None and labels and isinstance(market.get("outcomes"), list):
        winner_flags = []
        for outcome in market.get("outcomes", []):
            if isinstance(outcome, dict):
                winner_flags.append(bool(outcome.get("winner") or outcome.get("isWinner")))
            else:
                winner_flags.append(False)
        if any(winner_flags):
            outcome_yes = _parse_yes_outcome(labels, winner_flags)

    if outcome_yes is None and prices:
        outcome_yes = _parse_yes_outcome(labels, prices)
        if outcome_yes is not None:
            resolved = resolved or any(price >= 0.999 or price <= 0.001 for price in prices)

    resolved_at = None
    for field in ("resolvedAt", "resolveDate", "closedTime", "endDate", "updatedAt"):
        if market.get(field):
            try:
                resolved_at = datetime.fromisoformat(str(market[field]).replace("Z", "+00:00"))
                break
            except ValueError:
                continue

    return {
        "resolved": resolved and outcome_yes is not None,
        "outcome_yes": outcome_yes,
        "resolved_at": resolved_at,
    }


def _infer_event_type(category: str, question: str) -> str:
    text = f"{category} {question}".lower()
    if any(term in text for term in ("fed", "inflation", "cpi", "fomc", "interest rate", "gdp", "unemployment")):
        return "economics"
    if any(term in text for term in ("election", "president", "senate", "house", "governor", "vote", "campaign")):
        return "politics"
    if any(term in text for term in ("bitcoin", "ethereum", "solana", "crypto", "etf", "defi", "token")):
        return "crypto"
    if any(term in text for term in ("regulation", "bill", "court", "law", "lawsuit", "sec", "ai act")):
        return "regulation"
    if any(term in text for term in ("war", "ceasefire", "nato", "china", "taiwan", "ukraine", "geopolitical")):
        return "geopolitics"
    if any(term in text for term in ("match", "champion", "league", "cup", "goal", "nfl", "nba", "mlb", "epl")):
        return "sports"
    return "generic"


class PolymarketFetcher:
    def __init__(self):
        self.base = cfg.POLYMARKET_API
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

    async def fetch_active_markets(
        self,
        limit: int = 100,
        min_volume_usd: float = 10_000,
        categories: Optional[list[str]] = None,
    ) -> list[PolymarketEvent]:
        if not self.session:
            raise RuntimeError("Use as async context manager")

        params: dict = {
            "closed": "false",
            "limit": limit,
            "order": "volume",
            "ascending": "false",
        }
        if categories:
            params["tag"] = ",".join(categories)

        try:
            async with self.session.get(f"{self.base}/markets", params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
        except Exception as exc:
            logger.error("Polymarket API error: %s", exc)
            return []

        markets = data if isinstance(data, list) else data.get("data", [])
        fetched_at = datetime.now(timezone.utc)
        events: list[PolymarketEvent] = []

        for market in markets:
            outcomes = market.get("outcomes", [])
            if len(outcomes) != 2:
                continue
            volume = float(market.get("volume", 0) or 0)
            if volume < min_volume_usd:
                continue

            end_date: Optional[datetime] = None
            if market.get("endDate"):
                try:
                    end_date = datetime.fromisoformat(market["endDate"].replace("Z", "+00:00"))
                except ValueError:
                    pass

            events.append(
                PolymarketEvent(
                    id=str(market.get("id", uuid.uuid4())),
                    question=market.get("question", ""),
                    category=market.get("category", ""),
                    event_type=_infer_event_type(market.get("category", ""), market.get("question", "")),
                    end_date=end_date,
                    market_yes_prob=_extract_yes_probability(market),
                    volume_usd=volume,
                    liquidity_usd=float(market.get("liquidity", 0) or 0),
                    url=f"https://polymarket.com/event/{market.get('slug', market.get('id', ''))}",
                    market_snapshot_at=fetched_at,
                )
            )

        logger.info("Polymarket: fetched %d active markets", len(events))
        return events

    async def fetch_market_by_id(self, market_id: str) -> Optional[PolymarketEvent]:
        if not self.session:
            raise RuntimeError("Use as async context manager")
        try:
            async with self.session.get(f"{self.base}/markets/{market_id}") as resp:
                resp.raise_for_status()
                market = await resp.json()
            return PolymarketEvent(
                id=str(market.get("id", market_id)),
                question=market.get("question", ""),
                category=market.get("category", ""),
                event_type=_infer_event_type(market.get("category", ""), market.get("question", "")),
                market_yes_prob=_extract_yes_probability(market),
                volume_usd=float(market.get("volume", 0) or 0),
                liquidity_usd=float(market.get("liquidity", 0) or 0),
                url=f"https://polymarket.com/event/{market.get('slug', market_id)}",
                market_snapshot_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.warning("Could not fetch market %s: %s", market_id, exc)
            return None

    async def fetch_resolution(self, market_id: str) -> dict:
        if not self.session:
            raise RuntimeError("Use as async context manager")
        try:
            async with self.session.get(f"{self.base}/markets/{market_id}") as resp:
                resp.raise_for_status()
                market = await resp.json()
            payload = _extract_resolution(market)
            payload["event_id"] = market_id
            return payload
        except Exception as exc:
            logger.warning("Could not fetch resolution for market %s: %s", market_id, exc)
            return {"event_id": market_id, "resolved": False, "outcome_yes": None, "resolved_at": None}


class MispricingDetector:
    def __init__(self, edge_threshold_pp: float = None, min_confidence: float = None):
        self.edge_threshold = edge_threshold_pp or cfg.EDGE_THRESHOLD
        self.min_confidence = min_confidence or cfg.CONFIDENCE_MIN

    def evaluate(self, event: PolymarketEvent, sim: SimulationResult) -> Optional[AlphaSignal]:
        edge = sim.ai_probability - event.market_yes_prob

        if sim.confidence < self.min_confidence:
            logger.debug(
                "Skip [%s]: confidence %.2f < %.2f",
                event.question[:50],
                sim.confidence,
                self.min_confidence,
            )
            return None

        abs_edge = abs(edge)
        if abs_edge < self.edge_threshold:
            logger.debug(
                "No signal [%s]: edge %.1fpp < %.1fpp threshold",
                event.question[:50],
                abs_edge,
                self.edge_threshold,
            )
            return None

        signal_type = SignalType.BUY if edge > 0 else SignalType.SELL
        strength = SignalStrength.STRONG if abs_edge >= 20 else SignalStrength.MODERATE

        signal = AlphaSignal(
            id=uuid.uuid4().hex[:10],
            event=event,
            simulation=sim,
            signal_type=signal_type,
            strength=strength,
            edge_pp=round(edge, 1),
            notes=sim.reasoning_summary[:200] if sim.reasoning_summary else "",
        )

        logger.info(
            "SIGNAL %-6s [%s] edge=%+.1fpp conf=%.0f%% strength=%s",
            signal_type.value,
            event.question[:55],
            edge,
            sim.confidence * 100,
            strength.value,
        )
        return signal

    def batch_evaluate(self, pairs: list[tuple[PolymarketEvent, SimulationResult]]) -> list[AlphaSignal]:
        deduped: dict[str, AlphaSignal] = {}
        for event, sim in pairs:
            signal = self.evaluate(event, sim)
            if signal is None:
                continue
            current = deduped.get(event.id)
            if current is None or abs(signal.edge_pp) > abs(current.edge_pp):
                deduped[event.id] = signal

        signals = sorted(deduped.values(), key=lambda signal: abs(signal.edge_pp), reverse=True)
        logger.info("Detector: %d signals from %d pairs", len(signals), len(pairs))
        return signals


def format_signals_report(signals: list[AlphaSignal]) -> str:
    if not signals:
        return "\n  No signals above threshold.\n"
    lines = [
        "\n" + "=" * 60,
        f"  AI Alpha Engine - {len(signals)} Signal(s)",
        "=" * 60,
    ]
    for signal in signals:
        lines.append(signal.summary)
        if signal.notes:
            lines.append(f"  Reasoning: {signal.notes[:120]}")
        lines.append(f"  URL: {signal.event.url}")
        lines.append("-" * 60)
    return "\n".join(lines)
