"""
run.py — Standalone CLI runner for AI Alpha Engine.

Usage:
  python run.py                        # full scan, print signals
  python run.py --markets 10           # limit to 10 Polymarket markets
  python run.py --demo                 # demo mode (mock data, no API keys needed)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

logging.basicConfig(level=logging.WARNING)  # suppress verbose logs in CLI
console = Console()


# ══════════════════════════════════════════════════════════════
# Demo mode (no API keys required)
# ══════════════════════════════════════════════════════════════

async def run_demo():
    """Print a realistic demo output without calling any external APIs."""
    from config import (
        PolymarketEvent, SimulationResult, AlphaSignal,
        SignalType, SignalStrength,
    )
    from datetime import timezone
    import uuid

    demo_signals = [
        AlphaSignal(
            id="demo_001",
            event=PolymarketEvent(
                id="pm_001",
                question="Will the Federal Reserve cut rates at the June 2025 FOMC?",
                category="Economics",
                market_yes_prob=38.0,
                volume_usd=2_400_000,
                url="https://polymarket.com/event/fed-rate-cut-june-2025",
            ),
            simulation=SimulationResult(
                event_id="pm_001",
                ai_probability=61.0,
                confidence=0.82,
                agent_consensus=0.74,
                reasoning_summary=(
                    "Agents broadly agree that recent CPI softening and Waller's dovish signals "
                    "make a June cut more likely than market odds suggest. "
                    "GraphRAG shows strong 'Fed → rate_cut' relation cluster."
                ),
                graphrag_score=0.64,
                oasis_score=0.59,
                sentiment_score=0.31,
            ),
            signal_type=SignalType.BUY,
            strength=SignalStrength.STRONG,
            edge_pp=23.0,
        ),
        AlphaSignal(
            id="demo_002",
            event=PolymarketEvent(
                id="pm_002",
                question="Will the EU delay enforcement of the AI Act beyond 2025?",
                category="Regulation",
                market_yes_prob=27.0,
                volume_usd=810_000,
                url="https://polymarket.com/event/eu-ai-act-delay-2025",
            ),
            simulation=SimulationResult(
                event_id="pm_002",
                ai_probability=54.0,
                confidence=0.76,
                agent_consensus=0.68,
                reasoning_summary=(
                    "Policy insiders and geopolitical analysts converge: industry lobbying has "
                    "significantly weakened enforcement timeline. Market is pricing this as less "
                    "likely than the evidence suggests."
                ),
                graphrag_score=0.58,
                oasis_score=0.51,
                sentiment_score=0.18,
            ),
            signal_type=SignalType.BUY,
            strength=SignalStrength.STRONG,
            edge_pp=27.0,
        ),
        AlphaSignal(
            id="demo_003",
            event=PolymarketEvent(
                id="pm_003",
                question="Will Argentina re-peg the peso to the USD by end of 2025?",
                category="Geopolitics",
                market_yes_prob=61.0,
                volume_usd=340_000,
                url="https://polymarket.com/event/argentina-peso-repeg-2025",
            ),
            simulation=SimulationResult(
                event_id="pm_003",
                ai_probability=55.0,
                confidence=0.61,
                agent_consensus=0.52,
                reasoning_summary=(
                    "Agent consensus is split. Recent economic advisor resignation adds uncertainty. "
                    "Edge below strong threshold — classified as WATCH."
                ),
                graphrag_score=0.49,
                oasis_score=0.53,
                sentiment_score=-0.14,
            ),
            signal_type=SignalType.SELL,
            strength=SignalStrength.MODERATE,
            edge_pp=-6.0,
        ),
    ]

    _print_signals(demo_signals, demo=True)


# ══════════════════════════════════════════════════════════════
# Real scan
# ══════════════════════════════════════════════════════════════

async def run_real(max_markets: int = 20):
    from ingest.collector import NewsIngestor
    from graphrag.builder import GraphRAGBuilder
    from estimator.probability import ProbabilityEstimator, rescore_news_sentiment
    from signals.polymarket import PolymarketFetcher, MispricingDetector

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

    console.print(Panel(
        "[bold #7c6bff]AI Alpha Engine[/] — Full Pipeline Scan\n"
        f"[dim]{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}[/]",
        box=box.DOUBLE_EDGE,
    ))

    with console.status("[bold green]Step 1/5  News ingest...[/]"):
        ingestor = NewsIngestor()
        news_items = await ingestor.ingest()
    console.print(f"  ✓ Ingested [bold]{len(news_items)}[/] articles")

    with console.status("[bold green]Step 2/5  Financial sentiment rescoring...[/]"):
        news_items = await rescore_news_sentiment(news_items)
    console.print(f"  ✓ Sentiment rescored (financial context, LLM-based)")

    with console.status("[bold green]Step 3/5  Building GraphRAG...[/]"):
        graph_builder = GraphRAGBuilder()
        await graph_builder.build(news_items)
        g = graph_builder.graph
    console.print(f"  ✓ Graph: [bold]{g.number_of_nodes()}[/] nodes / {g.number_of_edges()} edges")

    with console.status("[bold green]Step 4/5  Fetching Polymarket...[/]"):
        async with PolymarketFetcher() as pf:
            markets = await pf.fetch_active_markets(limit=max_markets, min_volume_usd=5_000)
    console.print(f"  ✓ Polymarket: [bold]{len(markets)}[/] markets")

    pairs = []
    estimator = ProbabilityEstimator(graph_builder)
    detector = MispricingDetector()
    with console.status(f"[bold green]Step 5/5  Estimating {len(markets)} events...[/]"):
        async with PolymarketFetcher() as pf:
            for event in markets:
                sim = await estimator.estimate(event, news_items)
                refreshed = await pf.fetch_market_by_id(event.id)
                pairs.append((refreshed or event, sim))

    signals = detector.batch_evaluate(pairs)
    console.print(f"  ✓ Signals: [bold]{len(signals)}[/] above threshold\n")

    _print_signals(signals)


# ══════════════════════════════════════════════════════════════
# Output formatter
# ══════════════════════════════════════════════════════════════

def _print_signals(signals, demo: bool = False):
    if demo:
        console.print(Panel("[dim]DEMO MODE — no real API calls[/]", style="dim"))

    if not signals:
        console.print("[yellow]No signals above threshold.[/]")
        return

    table = Table(
        title=f"⚡ {len(signals)} Alpha Signal(s)",
        box=box.SIMPLE_HEAD,
        show_lines=True,
        style="dim",
        title_style="bold #7c6bff",
    )
    table.add_column("Signal", style="bold", width=8)
    table.add_column("Event", max_width=42)
    table.add_column("Mkt %", justify="right", width=7)
    table.add_column("AI %", justify="right", width=7)
    table.add_column("Edge", justify="right", width=7)
    table.add_column("Conf", justify="right", width=6)
    table.add_column("Strength", width=10)

    for s in signals:
        sig_color = "green" if s.signal_type.value == "BUY" else "red" if s.signal_type.value == "SELL" else "yellow"
        edge_str = f"{s.edge_pp:+.1f}pp"
        table.add_row(
            f"[{sig_color}]{s.signal_type.value}[/]",
            s.event.question[:42],
            f"{s.event.market_yes_prob:.0f}%",
            f"[{sig_color}]{s.simulation.ai_probability:.0f}%[/]",
            f"[bold {sig_color}]{edge_str}[/]",
            f"{s.simulation.confidence:.0%}",
            f"[bold]{s.strength.value}[/]",
        )

    console.print(table)

    console.print("\n[bold]Reasoning summaries:[/]")
    for s in signals:
        edge_color = "green" if s.edge_pp > 0 else "red"
        console.print(
            f"  [{edge_color}]{s.signal_type.value}[/] [dim]{s.event.question[:55]}[/]\n"
            f"    [dim]{s.simulation.reasoning_summary[:160]}[/]\n"
            f"    🔗 {s.event.url}\n"
        )


# ══════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="AI Alpha Engine CLI")
    parser.add_argument("--demo",    action="store_true", help="Run in demo mode (no API keys)")
    parser.add_argument("--markets", type=int, default=20, help="Max Polymarket markets to analyse")
    args = parser.parse_args()

    if args.demo:
        asyncio.run(run_demo())
    else:
        asyncio.run(run_real(max_markets=args.markets))


if __name__ == "__main__":
    main()
