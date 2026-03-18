"""
ingest/collector.py — Multi-source news ingestion
Collects from Twitter/X, RSS feeds, and Reddit; normalises into NewsItem.

FIX 4 NOTE: Sentiment is intentionally left as NEUTRAL / 0.0 here.
  The estimator.probability.rescore_news_sentiment() function re-scores all
  items with LLM-based financial-context sentiment AFTER ingest.
  This two-pass design keeps ingest fast (no LLM calls) and lets the
  estimator apply context-aware scoring as a separate pipeline step.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import AsyncIterator

import aiohttp
import feedparser

from config import cfg, NewsItem, Sentiment

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# Sentiment stub (replaced by LLM rescoring in estimator)
# ══════════════════════════════════════════════════════════════

def _analyse_sentiment(text: str) -> tuple[Sentiment, float]:
    """
    Placeholder: returns NEUTRAL during ingest.
    Real financial sentiment is applied by rescore_news_sentiment() later.
    """
    return Sentiment.NEUTRAL, 0.0


def _make_id(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


# ══════════════════════════════════════════════════════════════
# RSS Collector
# ══════════════════════════════════════════════════════════════

class RSSCollector:
    """
    Fetches a list of RSS feed URLs, parses entries, and yields NewsItems.
    Uses feedparser (sync) wrapped in asyncio executor for non-blocking IO.
    """

    def __init__(self, feed_urls: list[str] | None = None):
        self.feed_urls = feed_urls or cfg.RSS_FEEDS

    async def fetch_all(self) -> list[NewsItem]:
        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, self._parse_feed, url)
            for url in self.feed_urls
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: list[NewsItem] = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning("RSS error: %s", r)
            else:
                items.extend(r)
        logger.info("RSS: collected %d articles from %d feeds", len(items), len(self.feed_urls))
        return items

    def _parse_feed(self, url: str) -> list[NewsItem]:
        feed = feedparser.parse(url)
        items = []
        for entry in feed.entries[:30]:          # cap per feed
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            text = f"{title}. {summary}"
            sentiment, score = _analyse_sentiment(text)
            published = entry.get("published_parsed")
            pub_dt = datetime(*published[:6], tzinfo=timezone.utc) if published else datetime.utcnow()

            items.append(NewsItem(
                id=_make_id(title + str(pub_dt)),
                headline=title,
                body=summary,
                source=feed.feed.get("title", url),
                url=entry.get("link", ""),
                published_at=pub_dt,
                sentiment=sentiment,
                sentiment_score=score,
                keywords=self._extract_keywords(text),
            ))
        return items

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        """Very simple keyword extraction — replace with spaCy/KeyBERT for production."""
        STOPWORDS = {"the","a","an","in","of","to","and","or","is","are","was","with","for","on","at"}
        words = [w.lower().strip(".,!?;:\"'") for w in text.split()]
        seen: dict[str, int] = {}
        for w in words:
            if len(w) > 4 and w not in STOPWORDS:
                seen[w] = seen.get(w, 0) + 1
        return [w for w, _ in sorted(seen.items(), key=lambda x: -x[1])[:8]]


# ══════════════════════════════════════════════════════════════
# Twitter / X Collector
# ══════════════════════════════════════════════════════════════

class TwitterCollector:
    """
    Searches recent tweets via Twitter API v2.
    Requires TWITTER_BEARER_TOKEN.
    """

    BASE_URL = "https://api.twitter.com/2/tweets/search/recent"
    QUERIES = [
        "Federal Reserve interest rates -is:retweet lang:en",
        "Polymarket prediction market -is:retweet lang:en",
        "EU AI regulation policy -is:retweet lang:en",
        "geopolitical risk market -is:retweet lang:en",
    ]

    def __init__(self):
        self.headers = {"Authorization": f"Bearer {cfg.TWITTER_BEARER}"}

    async def fetch_all(self) -> list[NewsItem]:
        if not cfg.TWITTER_BEARER:
            logger.warning("Twitter: no bearer token — skipping")
            return []

        async with aiohttp.ClientSession() as session:
            tasks = [self._search(session, q) for q in self.QUERIES]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        items: list[NewsItem] = []
        for r in results:
            if isinstance(r, list):
                items.extend(r)
        logger.info("Twitter: collected %d tweets", len(items))
        return items

    async def _search(self, session: aiohttp.ClientSession, query: str) -> list[NewsItem]:
        params = {
            "query": query,
            "max_results": 50,
            "tweet.fields": "created_at,author_id,text",
        }
        async with session.get(self.BASE_URL, headers=self.headers, params=params) as resp:
            if resp.status != 200:
                logger.warning("Twitter %d for query: %s", resp.status, query)
                return []
            data = await resp.json()

        items = []
        for tweet in data.get("data", []):
            text = tweet["text"]
            sentiment, score = _analyse_sentiment(text)
            items.append(NewsItem(
                id=_make_id(tweet["id"]),
                headline=text[:120],
                body=text,
                source="Twitter/X",
                url=f"https://x.com/i/web/status/{tweet['id']}",
                published_at=datetime.fromisoformat(
                    tweet.get("created_at", datetime.utcnow().isoformat()).replace("Z", "+00:00")
                ),
                sentiment=sentiment,
                sentiment_score=score,
                keywords=self._extract_keywords(text),
            ))
        return items

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        return [w.lstrip("#@").lower() for w in text.split() if len(w) > 4][:6]


# ══════════════════════════════════════════════════════════════
# Reddit Collector
# ══════════════════════════════════════════════════════════════

class RedditCollector:
    """Pulls hot posts from finance/prediction subreddits via public JSON API."""

    SUBREDDITS = ["wallstreetbets", "Economics", "geopolitics", "PredictionMarkets"]

    async def fetch_all(self) -> list[NewsItem]:
        async with aiohttp.ClientSession(headers={"User-Agent": cfg.REDDIT_USER_AGENT}) as session:
            tasks = [self._fetch_sub(session, sub) for sub in self.SUBREDDITS]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        items: list[NewsItem] = []
        for r in results:
            if isinstance(r, list):
                items.extend(r)
        logger.info("Reddit: collected %d posts", len(items))
        return items

    async def _fetch_sub(self, session: aiohttp.ClientSession, sub: str) -> list[NewsItem]:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit=25"
        async with session.get(url) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()

        items = []
        for child in data.get("data", {}).get("children", []):
            post = child["data"]
            text = f"{post.get('title','')}. {post.get('selftext','')[:300]}"
            sentiment, score = _analyse_sentiment(text)
            items.append(NewsItem(
                id=_make_id(post["id"]),
                headline=post.get("title", "")[:120],
                body=post.get("selftext", "")[:500],
                source=f"Reddit/r/{sub}",
                url=f"https://reddit.com{post.get('permalink','')}",
                published_at=datetime.fromtimestamp(post.get("created_utc", 0), tz=timezone.utc),
                sentiment=sentiment,
                sentiment_score=score,
                keywords=self._extract_keywords(text),
            ))
        return items

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        STOP = {"the","a","an","in","of","to","and","or","is","are","i","it","this","that","my","we"}
        words = [w.lower().strip(".,!?") for w in text.split() if len(w) > 4]
        return [w for w in words if w not in STOP][:8]


# ══════════════════════════════════════════════════════════════
# Master Ingestor
# ══════════════════════════════════════════════════════════════

class NewsIngestor:
    """
    Runs all collectors in parallel, deduplicates by ID, returns merged list.
    """

    def __init__(self):
        self.rss     = RSSCollector()
        self.twitter = TwitterCollector()
        self.reddit  = RedditCollector()

    async def ingest(self) -> list[NewsItem]:
        rss_items, tw_items, rd_items = await asyncio.gather(
            self.rss.fetch_all(),
            self.twitter.fetch_all(),
            self.reddit.fetch_all(),
        )
        all_items = rss_items + tw_items + rd_items

        # Deduplicate by ID
        seen: set[str] = set()
        unique = []
        for item in all_items:
            if item.id not in seen:
                seen.add(item.id)
                unique.append(item)

        logger.info("Ingest complete: %d unique items", len(unique))
        return unique
