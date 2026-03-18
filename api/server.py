"""
api/server.py - FastAPI server for AI Alpha Engine.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator

from fastapi import BackgroundTasks, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backtesting.tracker import BacktestTracker
from config import AlphaSignal, CrossMarketSignal, MarketQuote, PolymarketEvent
from estimator.probability import ProbabilityEstimator, rescore_news_sentiment
from graphrag.builder import GraphRAGBuilder
from ingest.collector import NewsIngestor
from signals.cross_arbitrage import CrossMarketAnalyzer
from signals.event_matcher import EventMatcher
from signals.manifold import ManifoldFetcher
from signals.metaculus import MetaculusFetcher
from signals.polymarket import MispricingDetector, PolymarketFetcher, format_signals_report

STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s - %(message)s")


class AppState:
    def __init__(self):
        self.ai_signals: list[AlphaSignal] = []
        self.cross_signals: list[CrossMarketSignal] = []
        self.markets: list[PolymarketEvent] = []
        self.cross_summary: dict = {}
        self.last_scan: datetime | None = None
        self.is_scanning: bool = False
        self.ws_clients: list[WebSocket] = []
        self.scan_lock = asyncio.Lock()
        self.signal_index: dict[str, AlphaSignal] = {}


state = AppState()
graph_builder = GraphRAGBuilder()
backtest_tracker = BacktestTracker()
event_matcher = EventMatcher()
cross_market_analyzer = CrossMarketAnalyzer()


def _polymarket_quote(event: PolymarketEvent) -> MarketQuote:
    return MarketQuote(
        platform="polymarket",
        market_id=event.id,
        question=event.question,
        category=event.category,
        event_type=event.event_type,
        yes_prob=event.market_yes_prob,
        volume_usd=event.volume_usd,
        liquidity_usd=event.liquidity_usd,
        url=event.url,
        close_time=event.end_date,
        snapshot_at=event.market_snapshot_at,
    )


def _all_signal_payloads() -> list[dict]:
    ai_payloads = [_signal_to_dict(signal) for signal in state.ai_signals]
    cross_payloads = [_cross_signal_to_dict(signal) for signal in state.cross_signals]
    return sorted(ai_payloads + cross_payloads, key=lambda item: item["created_at"], reverse=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("AI Alpha Engine starting up...")
    asyncio.create_task(run_scan())
    asyncio.create_task(scheduled_scans())
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="AI Alpha Engine",
    description="Prediction market mispricing detector powered by GraphRAG + OASIS",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _refresh_market_snapshots(
    fetcher: PolymarketFetcher,
    markets: list[PolymarketEvent],
) -> list[PolymarketEvent]:
    refreshed = await asyncio.gather(
        *[fetcher.fetch_market_by_id(market.id) for market in markets],
        return_exceptions=True,
    )

    latest_markets: list[PolymarketEvent] = []
    for original, updated in zip(markets, refreshed):
        if isinstance(updated, PolymarketEvent):
            if not updated.end_date:
                updated.end_date = original.end_date
            if not updated.category:
                updated.category = original.category
            if not updated.url:
                updated.url = original.url
            latest_markets.append(updated)
        else:
            latest_markets.append(original)
    return latest_markets


async def run_scan(max_markets: int = 30):
    async with state.scan_lock:
        if state.is_scanning:
            logger.info("Scan already in progress, skipping.")
            return
        state.is_scanning = True

        await _broadcast({"type": "scan_start", "ts": datetime.utcnow().isoformat()})
        try:
            logger.info("Step 1/5: News ingest...")
            ingestor = NewsIngestor()
            news_items = await ingestor.ingest()
            await _broadcast({"type": "log", "msg": f"Ingested {len(news_items)} articles"})

            logger.info("Step 2/5: Financial sentiment rescoring...")
            news_items = await rescore_news_sentiment(news_items)
            await _broadcast({"type": "log", "msg": "Financial sentiment rescored"})

            logger.info("Step 3/5: Building GraphRAG...")
            await graph_builder.build(news_items)
            await _broadcast(
                {"type": "log", "msg": f"GraphRAG: {graph_builder.graph.number_of_nodes()} nodes"}
            )

            logger.info("Step 4/5: Fetching Polymarket...")
            async with PolymarketFetcher() as fetcher:
                markets = await fetcher.fetch_active_markets(
                    limit=max_markets,
                    min_volume_usd=5_000,
                )
                state.markets = markets
                await _broadcast({"type": "log", "msg": f"Polymarket: {len(markets)} markets"})

                logger.info("Step 5/5: Running estimator + detector...")
                estimator = ProbabilityEstimator(graph_builder)
                detector = MispricingDetector()

                pairs = []
                ai_results_by_event: dict[str, object] = {}
                for event in markets[:max_markets]:
                    sim = await estimator.estimate(event, news_items)
                    pairs.append((event, sim))
                    ai_results_by_event[event.id] = sim

                latest_markets = await _refresh_market_snapshots(fetcher, [event for event, _ in pairs])
                refreshed_pairs = [
                    (latest_market, sim)
                    for latest_market, (_, sim) in zip(latest_markets, pairs)
                ]
                state.markets = latest_markets
                resolution_payloads = await asyncio.gather(
                    *[fetcher.fetch_resolution(event_id) for event_id in backtest_tracker.unresolved_event_ids()],
                    return_exceptions=True,
                )

            async with ManifoldFetcher() as manifold_fetcher, MetaculusFetcher() as metaculus_fetcher:
                manifold_quotes, metaculus_quotes = await asyncio.gather(
                    manifold_fetcher.fetch_markets(limit=max_markets * 3),
                    metaculus_fetcher.fetch_questions(limit=max_markets * 3),
                )

            polymarket_quotes = [_polymarket_quote(event) for event in latest_markets]
            matched_manifold, matched_metaculus = await asyncio.gather(
                event_matcher.match_quotes(polymarket_quotes, manifold_quotes),
                event_matcher.match_quotes(polymarket_quotes, metaculus_quotes),
            )

            new_signals = detector.batch_evaluate(refreshed_pairs)
            state.signal_index = {signal.event.id: signal for signal in new_signals}
            state.ai_signals = list(state.signal_index.values())
            state.cross_signals = cross_market_analyzer.analyze(
                matched_manifold,
                matched_metaculus,
                ai_results_by_event,
            )
            state.cross_summary = {
                "polymarket_markets": len(polymarket_quotes),
                "manifold_quotes": len(manifold_quotes),
                "metaculus_quotes": len(metaculus_quotes),
                "matched_manifold_events": len(matched_manifold),
                "matched_metaculus_events": len(matched_metaculus),
                "cross_signal_count": len(state.cross_signals),
                "recent_cross_signals": [_cross_signal_to_dict(signal) for signal in state.cross_signals[:10]],
            }
            state.last_scan = datetime.utcnow()
            backtest_tracker.record_signals(state.ai_signals)
            resolved_updates = backtest_tracker.sync_resolutions(
                [payload for payload in resolution_payloads if isinstance(payload, dict)]
            )

            await _broadcast(
                {
                    "type": "scan_complete",
                    "signal_count": len(state.ai_signals) + len(state.cross_signals),
                    "market_count": len(state.markets),
                    "resolved_updates": resolved_updates,
                    "ts": state.last_scan.isoformat(),
                }
            )

            for signal in state.ai_signals:
                await _broadcast({"type": "signal", "data": _signal_to_dict(signal)})
            for signal in state.cross_signals:
                await _broadcast({"type": "signal", "data": _cross_signal_to_dict(signal)})

            print(format_signals_report(state.ai_signals))

        except Exception as exc:
            logger.exception("Scan error: %s", exc)
            await _broadcast({"type": "error", "msg": str(exc)})
        finally:
            state.is_scanning = False


async def scheduled_scans(interval_minutes: int = 30):
    while True:
        await asyncio.sleep(interval_minutes * 60)
        logger.info("Scheduled scan starting...")
        await run_scan()


async def _broadcast(message: dict):
    payload = json.dumps(message)
    dead: list[WebSocket] = []
    for ws in state.ws_clients:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state.ws_clients.remove(ws)


def _signal_to_dict(signal: AlphaSignal) -> dict:
    return {
        "id": signal.id,
        "signal_family": "ai_market",
        "event": signal.event.question,
        "category": signal.event.category,
        "event_type": signal.event.event_type,
        "market_odds": signal.event.market_yes_prob,
        "market_snapshot_at": signal.event.market_snapshot_at.isoformat() if signal.event.market_snapshot_at else None,
        "ai_predicted": signal.simulation.ai_probability,
        "edge_pp": signal.edge_pp,
        "signal_type": signal.signal_type.value,
        "strength": signal.strength.value,
        "confidence": signal.simulation.confidence,
        "llm_probability": signal.simulation.llm_probability,
        "oasis_probability": signal.simulation.oasis_probability,
        "reasoning": signal.simulation.reasoning_summary,
        "url": signal.event.url,
        "created_at": signal.created_at.isoformat(),
    }


def _cross_signal_to_dict(signal: CrossMarketSignal) -> dict:
    return {
        "id": signal.id,
        "signal_family": signal.signal_kind.value.lower(),
        "event": signal.title,
        "category": signal.category,
        "event_type": signal.event_type,
        "market_odds": signal.primary_yes_prob,
        "market_snapshot_at": None,
        "ai_predicted": signal.ai_probability if signal.ai_probability is not None else signal.secondary_yes_prob,
        "edge_pp": signal.net_edge_pp,
        "signal_type": signal.signal_type.value,
        "strength": signal.strength.value,
        "confidence": signal.confidence,
        "llm_probability": None,
        "oasis_probability": None,
        "reasoning": signal.reasoning,
        "url": signal.primary_url or signal.secondary_url or "",
        "created_at": signal.created_at.isoformat(),
        "primary_platform": signal.primary_platform,
        "secondary_platform": signal.secondary_platform,
        "secondary_yes_prob": signal.secondary_yes_prob,
        "spread_pp": signal.spread_pp,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "signals": len(state.ai_signals) + len(state.cross_signals),
        "markets_tracked": len(state.markets),
        "backtest_resolved": backtest_tracker.summary()["resolved_signals"],
        "last_scan": state.last_scan.isoformat() if state.last_scan else None,
        "scanning": state.is_scanning,
    }


@app.get("/signals")
async def get_signals(min_edge: float = 0.0, signal_type: str | None = None):
    results = _all_signal_payloads()
    if min_edge > 0:
        results = [signal for signal in results if abs(signal["edge_pp"]) >= min_edge]
    if signal_type:
        results = [signal for signal in results if signal["signal_type"] == signal_type.upper()]
    return {"signals": results, "count": len(results)}


@app.get("/markets")
async def get_markets():
    return {
        "markets": [
            {
                "id": market.id,
                "question": market.question,
                "category": market.category,
                "event_type": market.event_type,
                "yes_prob": market.market_yes_prob,
                "snapshot_at": market.market_snapshot_at.isoformat() if market.market_snapshot_at else None,
                "volume_usd": market.volume_usd,
                "url": market.url,
            }
            for market in state.markets
        ],
        "count": len(state.markets),
    }


@app.get("/cross-market/summary")
async def get_cross_market_summary():
    return state.cross_summary


class ScanRequest(BaseModel):
    max_markets: int = 20


@app.get("/backtest/summary")
async def get_backtest_summary():
    return backtest_tracker.summary()


@app.get("/backtest/records")
async def get_backtest_records(status: str | None = None, limit: int = 200):
    records = [record.model_dump(mode="json") for record in backtest_tracker.get_records(status=status, limit=limit)]
    return {"records": records, "count": len(records)}


@app.get("/backtest/export")
async def export_backtest(fmt: str = "json"):
    fmt = fmt.lower()
    if fmt == "csv":
        return Response(
            content=backtest_tracker.export_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="backtest_export.csv"'},
        )
    return Response(
        content=backtest_tracker.export_json(),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="backtest_export.json"'},
    )


@app.post("/scan")
async def trigger_scan(body: ScanRequest, background_tasks: BackgroundTasks):
    if state.is_scanning:
        return {"status": "already_scanning"}
    background_tasks.add_task(run_scan, body.max_markets)
    return {"status": "scan_started", "max_markets": body.max_markets}


@app.websocket("/ws/signals")
async def ws_signals(websocket: WebSocket):
    await websocket.accept()
    state.ws_clients.append(websocket)
    logger.info("WS client connected (%d total)", len(state.ws_clients))

    for signal in _all_signal_payloads():
        await websocket.send_text(json.dumps({"type": "signal", "data": signal}))

    try:
        while True:
            msg = await websocket.receive_text()
            if msg.strip() == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        state.ws_clients.remove(websocket)
        logger.info("WS client disconnected (%d remaining)", len(state.ws_clients))


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def dashboard():
    html_path = STATIC_DIR / "dashboard.html"
    if html_path.exists():
        return FileResponse(str(html_path), media_type="text/html")
    return {"error": "dashboard.html not found in api/static/"}
