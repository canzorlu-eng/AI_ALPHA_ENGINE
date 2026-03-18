"""
config.py - Shared settings and data models for AI Alpha Engine.
"""
from __future__ import annotations

import os
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Settings:
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    TWITTER_BEARER: str = os.getenv("TWITTER_BEARER_TOKEN", "")
    REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
    REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")
    REDDIT_USER_AGENT: str = os.getenv("REDDIT_USER_AGENT", "AlphaEngine/1.0")

    RSS_FEEDS: list[str] = [
        feed.strip()
        for feed in os.getenv("RSS_FEEDS", "https://feeds.reuters.com/reuters/businessNews").split(",")
    ]

    POLYMARKET_API: str = os.getenv("POLYMARKET_API_URL", "https://gamma-api.polymarket.com")
    POLYMARKET_CLOB: str = os.getenv("POLYMARKET_CLOB_URL", "https://clob.polymarket.com")
    MANIFOLD_API: str = os.getenv("MANIFOLD_API_URL", "https://manifold.markets/api/v0")
    METACULUS_API: str = os.getenv("METACULUS_API_URL", "https://www.metaculus.com/api2")

    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///alpha_engine.db")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    EDGE_THRESHOLD: float = float(os.getenv("EDGE_THRESHOLD_PP", "10"))
    CONFIDENCE_MIN: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
    ARB_MIN_SPREAD_PP: float = float(os.getenv("ARB_MIN_SPREAD_PP", "8"))
    ARB_MIN_LIQUIDITY: float = float(os.getenv("ARB_MIN_LIQUIDITY", "5000"))
    POLYMARKET_FEE_PP: float = float(os.getenv("POLYMARKET_FEE_PP", "2"))
    MANIFOLD_FEE_PP: float = float(os.getenv("MANIFOLD_FEE_PP", "2"))
    CROWD_MIN_EDGE_PP: float = float(os.getenv("CROWD_MIN_EDGE_PP", "10"))
    MATCH_MIN_KEYWORD_OVERLAP: int = int(os.getenv("MATCH_MIN_KEYWORD_OVERLAP", "2"))
    MATCH_DATE_TOLERANCE_DAYS: int = int(os.getenv("MATCH_DATE_TOLERANCE_DAYS", "14"))

    OASIS_AGENTS: int = int(os.getenv("OASIS_AGENT_COUNT", "200"))
    OASIS_ROUNDS: int = int(os.getenv("OASIS_ROUNDS", "20"))
    OASIS_MIN_AGENTS: int = int(os.getenv("OASIS_MIN_AGENT_COUNT", "48"))
    OASIS_MIN_ROUNDS: int = int(os.getenv("OASIS_MIN_ROUNDS", "6"))

    STATE_FORMAT_VERSION: int = int(os.getenv("STATE_FORMAT_VERSION", "1"))
    GRAPH_RETENTION_DAYS: int = int(os.getenv("GRAPH_RETENTION_DAYS", "30"))
    SENTIMENT_CACHE_TTL_DAYS: int = int(os.getenv("SENTIMENT_CACHE_TTL_DAYS", "14"))

    STATE_DIR: Path = Path(os.getenv("STATE_DIR", ".state"))
    GRAPH_STATE_PATH: Path = Path(os.getenv("GRAPH_STATE_PATH", ".state/graphrag_state.json"))
    SENTIMENT_CACHE_PATH: Path = Path(os.getenv("SENTIMENT_CACHE_PATH", ".state/sentiment_cache.json"))
    BACKTEST_STATE_PATH: Path = Path(os.getenv("BACKTEST_STATE_PATH", ".state/backtest_state.json"))


cfg = Settings()


class Sentiment(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class SignalType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    WATCH = "WATCH"


class SignalStrength(str, Enum):
    STRONG = "STRONG"
    MODERATE = "MODERATE"
    WEAK = "WEAK"


class BacktestStatus(str, Enum):
    OPEN = "OPEN"
    RESOLVED = "RESOLVED"


class CrossSignalKind(str, Enum):
    AI_EDGE = "AI_EDGE"
    DIRECT_ARBITRAGE = "DIRECT_ARBITRAGE"
    CROWD_DIVERGENCE = "CROWD_DIVERGENCE"


class NewsItem(BaseModel):
    id: str
    headline: str
    body: str = ""
    source: str
    url: str = ""
    published_at: datetime
    sentiment: Sentiment = Sentiment.NEUTRAL
    sentiment_score: float = 0.0
    keywords: list[str] = Field(default_factory=list)
    related_events: list[str] = Field(default_factory=list)


class GraphEntity(BaseModel):
    id: str
    name: str
    entity_type: str
    description: str = ""
    sentiment_weight: float = 0.0
    mentions: int = 1


class GraphRelation(BaseModel):
    source_id: str
    target_id: str
    relation: str
    weight: float = 1.0
    news_ids: list[str] = Field(default_factory=list)


class PolymarketEvent(BaseModel):
    id: str
    question: str
    category: str = ""
    event_type: str = "generic"
    end_date: Optional[datetime] = None
    market_yes_prob: float
    volume_usd: float = 0.0
    liquidity_usd: float = 0.0
    url: str = ""
    market_snapshot_at: Optional[datetime] = None


class SimulationResult(BaseModel):
    event_id: str
    ai_probability: float
    confidence: float
    agent_consensus: float
    reasoning_summary: str = ""
    graphrag_score: float = 0.0
    oasis_score: float = 0.0
    sentiment_score: float = 0.0
    llm_probability: float = 50.0
    llm_confidence: float = 0.0
    oasis_probability: float = 50.0
    oasis_confidence: float = 0.0


class AlphaSignal(BaseModel):
    id: str
    event: PolymarketEvent
    simulation: SimulationResult
    signal_type: SignalType
    strength: SignalStrength
    edge_pp: float
    created_at: datetime = Field(default_factory=datetime.utcnow)
    notes: str = ""

    @property
    def summary(self) -> str:
        arrow = "^" if self.signal_type == SignalType.BUY else "v" if self.signal_type == SignalType.SELL else "o"
        return (
            f"\nEvent:        {self.event.question}\n"
            f"Market odds:  {self.event.market_yes_prob:.0f}%\n"
            f"AI predicted: {self.simulation.ai_probability:.0f}%\n"
            f"Edge:         {self.edge_pp:+.1f}pp\n"
            f"-> {arrow} {self.signal_type.value} SIGNAL  "
            f"(conf: {self.simulation.confidence:.0%}  strength: {self.strength.value})\n"
        )


class BacktestRecord(BaseModel):
    id: str
    signal_id: str
    event_id: str
    event_question: str
    category: str = ""
    event_type: str = "generic"
    signal_type: SignalType
    strength: SignalStrength
    market_snapshot_prob: float
    ai_probability: float
    confidence: float
    edge_pp: float
    llm_probability: float = 50.0
    llm_confidence: float = 0.0
    oasis_probability: float = 50.0
    oasis_confidence: float = 0.0
    created_at: datetime
    market_snapshot_at: Optional[datetime] = None
    status: BacktestStatus = BacktestStatus.OPEN
    resolved_at: Optional[datetime] = None
    outcome: Optional[str] = None
    outcome_yes: Optional[bool] = None
    brier_score: Optional[float] = None
    llm_brier_score: Optional[float] = None
    oasis_brier_score: Optional[float] = None


class MarketQuote(BaseModel):
    platform: str
    market_id: str
    question: str
    category: str = ""
    event_type: str = "generic"
    yes_prob: float
    volume_usd: float = 0.0
    liquidity_usd: float = 0.0
    url: str = ""
    close_time: Optional[datetime] = None
    snapshot_at: Optional[datetime] = None
    metadata: dict = Field(default_factory=dict)


class MatchedEvent(BaseModel):
    canonical_id: str
    title: str
    event_type: str = "generic"
    category: str = ""
    primary: MarketQuote
    related_quotes: list[MarketQuote] = Field(default_factory=list)
    rationale: str = ""


class CrossMarketSignal(BaseModel):
    id: str
    signal_kind: CrossSignalKind
    title: str
    primary_platform: str
    primary_market_id: str
    primary_url: str = ""
    secondary_platform: Optional[str] = None
    secondary_market_id: Optional[str] = None
    secondary_url: Optional[str] = None
    category: str = ""
    event_type: str = "generic"
    signal_type: SignalType = SignalType.WATCH
    strength: SignalStrength = SignalStrength.MODERATE
    spread_pp: float = 0.0
    net_edge_pp: float = 0.0
    ai_probability: Optional[float] = None
    primary_yes_prob: float = 0.0
    secondary_yes_prob: Optional[float] = None
    confidence: float = 0.0
    reasoning: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)
