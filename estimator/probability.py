"""
estimator/probability.py - Evidence-first probability estimator.

GraphRAG is used as a retriever and evidence organizer, not as a direct
probability model. Final probabilities come from two independent reasoners:
  1. OASIS-style agent simulation
  2. Direct LLM forecast
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from openai import AsyncOpenAI

from config import cfg, NewsItem, PolymarketEvent, SimulationResult, Sentiment
from graphrag.builder import GraphRAGBuilder
from agents.simulation import AgentSimulation

logger = logging.getLogger(__name__)

_llm = AsyncOpenAI(api_key=cfg.LLM_API_KEY, base_url=cfg.LLM_BASE_URL)

FINANCIAL_SENTIMENT_PROMPT = """\
You are a financial market sentiment analyst.
Score the following news headline/text for its likely impact on financial markets and
prediction market outcomes. Consider the financial context, not just the words.

Examples of tricky cases:
- "Fed rate cut fears grow" -> BULLISH for equities
- "Inflation surges unexpectedly" -> BEARISH
- "Unemployment rises sharply" -> BEARISH
- "Budget deficit narrows" -> BULLISH for bonds
- "AI regulation bill advances" -> depends on framing, possibly NEUTRAL

Return ONLY valid JSON (no prose):
{"sentiment": "bullish"|"bearish"|"neutral", "score": <-1.0 to 1.0>, "reason": "<10 words max>"}

Text: """

LLM_PREDICT_PROMPT = """\
You are a calibrated prediction forecaster.
Estimate the probability that the event resolves YES using only the evidence below.
Do not assume the market is correct and do not ask for market odds.
If the evidence is thin or mixed, stay close to 50 and lower your confidence.

Respond ONLY with valid JSON:
{"probability": <0-100>, "confidence": <0.0-1.0>, "key_reason": "<15 words max>"}
"""

_sentiment_cache: dict[str, tuple[Sentiment, float]] = {}


def _ensure_state_dir():
    cfg.STATE_DIR.mkdir(parents=True, exist_ok=True)


def _load_sentiment_cache() -> None:
    try:
        if not cfg.SENTIMENT_CACHE_PATH.exists():
            return
        raw = json.loads(cfg.SENTIMENT_CACHE_PATH.read_text(encoding="utf-8"))
        if raw.get("format_version") != cfg.STATE_FORMAT_VERSION:
            logger.info("Ignoring stale sentiment cache format version")
            return

        expires_before = datetime.now(timezone.utc) - timedelta(days=cfg.SENTIMENT_CACHE_TTL_DAYS)
        entries = raw.get("entries", {})
        for key, payload in entries.items():
            cached_at_raw = payload.get("cached_at")
            if cached_at_raw:
                try:
                    cached_at = datetime.fromisoformat(str(cached_at_raw))
                    if cached_at.tzinfo is None:
                        cached_at = cached_at.replace(tzinfo=timezone.utc)
                    if cached_at < expires_before:
                        continue
                except ValueError:
                    continue
            label = str(payload.get("sentiment", "neutral")).lower()
            sentiment = (
                Sentiment.BULLISH if label == "bullish"
                else Sentiment.BEARISH if label == "bearish"
                else Sentiment.NEUTRAL
            )
            _sentiment_cache[key] = (sentiment, float(payload.get("score", 0.0)))
        logger.info("Loaded %d sentiment cache entries", len(_sentiment_cache))
    except Exception as exc:
        logger.warning("Could not load sentiment cache: %s", exc)


def _persist_sentiment_cache() -> None:
    try:
        _ensure_state_dir()
        now = datetime.now(timezone.utc)
        payload = {
            key: {
                "sentiment": sentiment.value,
                "score": score,
                "cached_at": now.isoformat(),
            }
            for key, (sentiment, score) in _sentiment_cache.items()
        }
        cfg.SENTIMENT_CACHE_PATH.write_text(
            json.dumps(
                {
                    "format_version": cfg.STATE_FORMAT_VERSION,
                    "saved_at": now.isoformat(),
                    "entries": payload,
                },
                ensure_ascii=True,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not persist sentiment cache: %s", exc)


_load_sentiment_cache()


async def _financial_sentiment(text: str) -> tuple[Sentiment, float]:
    cache_key = text[:120]
    if cache_key in _sentiment_cache:
        return _sentiment_cache[cache_key]

    try:
        resp = await _llm.chat.completions.create(
            model=cfg.LLM_MODEL,
            messages=[{"role": "user", "content": FINANCIAL_SENTIMENT_PROMPT + text[:400]}],
            temperature=0.0,
            max_tokens=80,
        )
        raw = resp.choices[0].message.content.strip()
        data = json.loads(raw)
        score = float(data["score"])
        sentiment_label = data.get("sentiment", "neutral").lower()
        sentiment = (
            Sentiment.BULLISH if sentiment_label == "bullish"
            else Sentiment.BEARISH if sentiment_label == "bearish"
            else Sentiment.NEUTRAL
        )
        result = (sentiment, max(-1.0, min(1.0, score)))
    except Exception as exc:
        logger.debug("Financial sentiment LLM failed, using TextBlob: %s", exc)
        from textblob import TextBlob

        score = TextBlob(text).sentiment.polarity
        sentiment = (
            Sentiment.BULLISH if score > 0.1
            else Sentiment.BEARISH if score < -0.1
            else Sentiment.NEUTRAL
        )
        result = (sentiment, score)

    _sentiment_cache[cache_key] = result
    return result


async def rescore_news_sentiment(news_items: list[NewsItem], concurrency: int = 10) -> list[NewsItem]:
    semaphore = asyncio.Semaphore(concurrency)

    async def score_one(item: NewsItem):
        async with semaphore:
            text = f"{item.headline}. {item.body[:300]}"
            sentiment, score = await _financial_sentiment(text)
            item.sentiment = sentiment
            item.sentiment_score = score

    await asyncio.gather(*[score_one(item) for item in news_items], return_exceptions=True)
    _persist_sentiment_cache()
    logger.info("Rescored sentiment for %d news items", len(news_items))
    return news_items


def _clamp_confidence(value: float) -> float:
    return round(max(0.1, min(0.92, value)), 3)


def _weighted_average(values: list[float], weights: list[float]) -> float:
    total_weight = sum(weights)
    if total_weight <= 0:
        return sum(values) / len(values)
    return sum(value * weight for value, weight in zip(values, weights)) / total_weight


def _agreement_score(probabilities: list[float]) -> float:
    if len(probabilities) <= 1:
        return 1.0
    mean = sum(probabilities) / len(probabilities)
    variance = sum((prob - mean) ** 2 for prob in probabilities) / len(probabilities)
    std_dev = math.sqrt(variance)
    return max(0.0, 1.0 - std_dev / 25.0)


def _graph_evidence_confidence(graph_context: dict) -> float:
    if not graph_context.get("nodes"):
        return 0.15
    article_factor = min(graph_context.get("article_count", 0), 8) / 8.0
    relation_factor = min(graph_context.get("edge_count", 0), 10) / 10.0
    return _clamp_confidence(0.2 + 0.35 * article_factor + 0.25 * relation_factor)


def _build_context_summary(event: PolymarketEvent, graph_context: dict) -> str:
    lines = [
        f"Event: {event.question}",
        f"Category: {event.category or 'unknown'}",
        f"Event type: {event.event_type}",
    ]

    nodes = graph_context.get("nodes", [])[:8]
    if nodes:
        lines.append("Relevant entities:")
        for node in nodes:
            desc = node.get("description", "").strip()
            extra = f" - {desc}" if desc else ""
            lines.append(f"- {node.get('name', node.get('id', 'unknown'))}{extra}")

    edges = graph_context.get("edges", [])[:6]
    if edges:
        lines.append("Key relationships:")
        for edge in edges:
            source = edge.get("source_name") or edge.get("source", "")
            target = edge.get("target_name") or edge.get("target", "")
            relation = edge.get("relation", "related_to")
            lines.append(f"- {source} {relation} {target}")

    articles = graph_context.get("articles", [])[:6]
    if articles:
        lines.append("Recent evidence:")
        for article in articles:
            snippet = article.get("body", "").replace("\n", " ").strip()
            snippet = snippet[:180]
            lines.append(
                f"- [{article.get('source', 'unknown')}] {article.get('headline', '')}: {snippet}"
            )
    else:
        lines.append("Recent evidence: none found in the graph context.")

    return "\n".join(lines)


async def _llm_probability(event_question: str, context_summary: str) -> tuple[float, float, str]:
    prompt = f"Question: {event_question}\n\nEvidence:\n{context_summary[:2200]}"
    try:
        resp = await _llm.chat.completions.create(
            model=cfg.LLM_MODEL,
            messages=[
                {"role": "system", "content": LLM_PREDICT_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=120,
        )
        data = json.loads(resp.choices[0].message.content.strip())
        probability = max(2.0, min(98.0, float(data["probability"])))
        confidence = _clamp_confidence(float(data["confidence"]))
        reason = data.get("key_reason", "")
        return probability, confidence, reason
    except Exception as exc:
        logger.debug("LLM predictor error: %s", exc)
        return 50.0, 0.2, "LLM prediction unavailable."


@dataclass
class EnsembleResult:
    graph_conf: float
    oasis_prob: float
    oasis_conf: float
    llm_prob: float
    llm_conf: float
    final_prob: float
    final_conf: float
    reasoning_summary: str

    def describe(self) -> str:
        return (
            f"  Graph evidence conf: {self.graph_conf:.0%}\n"
            f"  OASIS:               {self.oasis_prob:.1f}% (conf={self.oasis_conf:.0%})\n"
            f"  LLM:                 {self.llm_prob:.1f}% (conf={self.llm_conf:.0%})\n"
            f"  -> Ensemble:         {self.final_prob:.1f}% (conf={self.final_conf:.0%})\n"
        )


class ProbabilityEstimator:
    def __init__(self, graph_builder: GraphRAGBuilder):
        self.graph_builder = graph_builder
        self.agent_sim = AgentSimulation(
            n_agents=cfg.OASIS_AGENTS,
            n_rounds=cfg.OASIS_ROUNDS,
        )

    async def estimate(self, event: PolymarketEvent, news_items: list[NewsItem]) -> SimulationResult:
        keywords = self._keywords_from_question(event.question)
        graph_context = self.graph_builder.query_event_context(keywords)
        context_summary = _build_context_summary(event, graph_context)
        graph_conf = _graph_evidence_confidence(graph_context)

        oasis_task = self.agent_sim.run(
            event_question=event.question,
            context_summary=context_summary,
            event_type=event.event_type,
            evidence_strength=graph_context.get("signal_strength", 0.0),
        )
        llm_task = _llm_probability(event.question, context_summary)
        oasis_result, llm_result = await asyncio.gather(oasis_task, llm_task)

        oasis_prob = oasis_result["ai_probability"]
        oasis_conf = _clamp_confidence(oasis_result["confidence"])
        llm_prob, llm_conf, llm_reason = llm_result

        final_prob = _weighted_average(
            [oasis_prob, llm_prob],
            [oasis_conf, llm_conf],
        )
        base_conf = _weighted_average([oasis_conf, llm_conf], [1.0, 1.0])
        final_conf = _clamp_confidence(
            base_conf * _agreement_score([oasis_prob, llm_prob]) * (0.55 + 0.45 * graph_conf)
        )

        ensemble = EnsembleResult(
            graph_conf=graph_conf,
            oasis_prob=oasis_prob,
            oasis_conf=oasis_conf,
            llm_prob=llm_prob,
            llm_conf=llm_conf,
            final_prob=round(final_prob, 1),
            final_conf=final_conf,
            reasoning_summary=(
                oasis_result.get("reasoning_summary", "") +
                (f" LLM: {llm_reason}" if llm_reason else "")
            ).strip(),
        )
        logger.info("Estimator [%s]:\n%s", event.question[:60], ensemble.describe())

        return SimulationResult(
            event_id=event.id,
            ai_probability=ensemble.final_prob,
            confidence=ensemble.final_conf,
            agent_consensus=oasis_result.get("agent_consensus", 0.5),
            reasoning_summary=ensemble.reasoning_summary,
            graphrag_score=graph_context.get("signal_strength", 0.0),
            oasis_score=oasis_prob / 100,
            sentiment_score=graph_context.get("avg_sentiment", 0.0),
            llm_probability=llm_prob,
            llm_confidence=llm_conf,
            oasis_probability=oasis_prob,
            oasis_confidence=oasis_conf,
        )

    @staticmethod
    def _keywords_from_question(question: str) -> list[str]:
        words = question.lower().replace("?", "").replace(",", "").split()
        return [word for word in words if len(word) > 3 and word not in {
            "will", "the", "a", "an", "in", "of", "to", "and", "or", "is", "are",
            "be", "by", "for", "on", "at", "this", "that", "with", "from", "its",
            "does", "did", "has", "have", "was", "were", "who", "what", "when", "how",
            "yes", "no", "resolve", "whether", "between", "more", "than", "per",
        }][:8]
