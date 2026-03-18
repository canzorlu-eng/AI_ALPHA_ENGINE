"""
signals/cross_arbitrage.py - Cross-market analyzer for arbitrage and crowd divergence.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from config import CrossMarketSignal, CrossSignalKind, MarketQuote, MatchedEvent, SignalStrength, SignalType, SimulationResult, cfg


def _strength(edge_pp: float) -> SignalStrength:
    return SignalStrength.STRONG if abs(edge_pp) >= 15 else SignalStrength.MODERATE


def _close_times_compatible(left: MarketQuote, right: MarketQuote) -> bool:
    if left.close_time is None or right.close_time is None:
        return True
    return abs((left.close_time - right.close_time).days) <= cfg.MATCH_DATE_TOLERANCE_DAYS


def _enough_liquidity(left: MarketQuote, right: MarketQuote) -> bool:
    return min(left.volume_usd + left.liquidity_usd, right.volume_usd + right.liquidity_usd) >= cfg.ARB_MIN_LIQUIDITY


class CrossMarketAnalyzer:
    def analyze(
        self,
        matched_manifold: list[MatchedEvent],
        matched_metaculus: list[MatchedEvent],
        ai_results: dict[str, SimulationResult],
    ) -> list[CrossMarketSignal]:
        signals: list[CrossMarketSignal] = []
        signals.extend(self._direct_arbitrage_signals(matched_manifold))
        signals.extend(self._crowd_divergence_signals(matched_metaculus, ai_results))
        signals.sort(key=lambda signal: abs(signal.net_edge_pp), reverse=True)
        return signals

    def _direct_arbitrage_signals(self, matches: list[MatchedEvent]) -> list[CrossMarketSignal]:
        signals: list[CrossMarketSignal] = []
        total_fees = cfg.POLYMARKET_FEE_PP + cfg.MANIFOLD_FEE_PP
        for match in matches:
            primary = match.primary
            for quote in match.related_quotes:
                if quote.platform != "manifold":
                    continue
                if not _close_times_compatible(primary, quote):
                    continue
                if not _enough_liquidity(primary, quote):
                    continue
                spread_pp = abs(primary.yes_prob - quote.yes_prob)
                net_edge = spread_pp - total_fees
                if net_edge < cfg.ARB_MIN_SPREAD_PP:
                    continue
                buy_primary = primary.yes_prob < quote.yes_prob
                signal_type = SignalType.BUY if buy_primary else SignalType.SELL
                title = f"{match.title} | {primary.platform} vs {quote.platform}"
                reasoning = (
                    f"Spread {spread_pp:.1f}pp, est. fees {total_fees:.1f}pp, net {net_edge:.1f}pp. "
                    f"{'Buy' if buy_primary else 'Sell'} {primary.platform} YES and hedge on {quote.platform}."
                )
                signals.append(
                    CrossMarketSignal(
                        id=uuid.uuid4().hex[:10],
                        signal_kind=CrossSignalKind.DIRECT_ARBITRAGE,
                        title=title,
                        primary_platform=primary.platform,
                        primary_market_id=primary.market_id,
                        primary_url=primary.url,
                        secondary_platform=quote.platform,
                        secondary_market_id=quote.market_id,
                        secondary_url=quote.url,
                        category=match.category,
                        event_type=match.event_type,
                        signal_type=signal_type,
                        strength=_strength(net_edge),
                        spread_pp=round(spread_pp, 2),
                        net_edge_pp=round(net_edge, 2),
                        primary_yes_prob=primary.yes_prob,
                        secondary_yes_prob=quote.yes_prob,
                        confidence=0.82,
                        reasoning=reasoning,
                    )
                )
        return signals

    def _crowd_divergence_signals(
        self,
        matches: list[MatchedEvent],
        ai_results: dict[str, SimulationResult],
    ) -> list[CrossMarketSignal]:
        signals: list[CrossMarketSignal] = []
        for match in matches:
            primary = match.primary
            ai_result = ai_results.get(primary.market_id)
            for quote in match.related_quotes:
                if quote.platform != "metaculus":
                    continue
                spread_pp = abs(primary.yes_prob - quote.yes_prob)
                if spread_pp < cfg.CROWD_MIN_EDGE_PP:
                    continue
                signal_type = SignalType.BUY if quote.yes_prob > primary.yes_prob else SignalType.SELL
                reasoning = (
                    f"Metaculus crowd forecast {quote.yes_prob:.1f}% vs Polymarket {primary.yes_prob:.1f}%. "
                    f"Gap {spread_pp:.1f}pp."
                )
                confidence = 0.78
                if ai_result is not None:
                    ai_gap = abs(ai_result.ai_probability - primary.yes_prob)
                    reasoning += f" AI model is {ai_result.ai_probability:.1f}%."
                    confidence = min(0.92, 0.68 + ai_gap / 100)
                signals.append(
                    CrossMarketSignal(
                        id=uuid.uuid4().hex[:10],
                        signal_kind=CrossSignalKind.CROWD_DIVERGENCE,
                        title=f"{match.title} | crowd divergence",
                        primary_platform=primary.platform,
                        primary_market_id=primary.market_id,
                        primary_url=primary.url,
                        secondary_platform=quote.platform,
                        secondary_market_id=quote.market_id,
                        secondary_url=quote.url,
                        category=match.category,
                        event_type=match.event_type,
                        signal_type=signal_type,
                        strength=_strength(spread_pp),
                        spread_pp=round(spread_pp, 2),
                        net_edge_pp=round(spread_pp, 2),
                        ai_probability=ai_result.ai_probability if ai_result else None,
                        primary_yes_prob=primary.yes_prob,
                        secondary_yes_prob=quote.yes_prob,
                        confidence=round(confidence, 3),
                        reasoning=reasoning,
                    )
                )
        return signals
