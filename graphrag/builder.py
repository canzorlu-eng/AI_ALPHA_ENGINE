"""
graphrag/builder.py - Incremental GraphRAG engine.

Builds a persistent in-memory graph from news, keeps article-level evidence
attached to entities/edges, and returns tighter event context for downstream
reasoning models.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone

import networkx as nx
from openai import AsyncOpenAI

from config import cfg, NewsItem, GraphEntity, GraphRelation

logger = logging.getLogger(__name__)

_llm = AsyncOpenAI(api_key=cfg.LLM_API_KEY, base_url=cfg.LLM_BASE_URL)

MERGE_THRESHOLD = 0.88
STOPWORDS = {
    "will", "the", "a", "an", "in", "of", "to", "and", "or", "is", "are",
    "be", "by", "for", "on", "at", "this", "that", "with", "from", "its",
    "does", "did", "has", "have", "was", "were", "who", "what", "when", "how",
    "yes", "no", "resolve", "whether", "between", "more", "than", "per",
}

ALIAS_MAP: dict[str, str] = {
    "fed": "federal_reserve",
    "federal reserve": "federal_reserve",
    "the fed": "federal_reserve",
    "us federal reserve": "federal_reserve",
    "fomc": "federal_reserve",
    "jerome powell": "powell_jerome",
    "jay powell": "powell_jerome",
    "chair powell": "powell_jerome",
    "eu": "european_union",
    "european union": "european_union",
    "ecb": "european_central_bank",
    "european central bank": "european_central_bank",
    "sec": "sec_us",
    "us sec": "sec_us",
    "donald trump": "trump_donald",
    "trump": "trump_donald",
    "joe biden": "biden_joe",
    "biden": "biden_joe",
    "elon musk": "musk_elon",
    "musk": "musk_elon",
    "openai": "openai",
    "open ai": "openai",
}

EXTRACT_PROMPT = """\
You are an expert knowledge graph builder. Extract named entities and their
relationships from the following news text.

Return a JSON object with exactly this schema:
{
  "entities": [
    {"id": "short_snake_id", "name": "Display Name", "entity_type": "person|org|policy|event|country|indicator", "description": "one sentence"}
  ],
  "relations": [
    {"source_id": "...", "target_id": "...", "relation": "supports|opposes|causes|affects|related_to|announces|fears|invests_in"}
  ]
}

Rules:
- Maximum 6 entities and 8 relations.
- entity_type must be one of: person, org, policy, event, country, indicator
- relation must be one of: supports, opposes, causes, affects, related_to, announces, fears, invests_in
- Use the entity's full common name in "name" (e.g. "Federal Reserve", not "Fed").
- Output ONLY the JSON, no prose, no markdown fences.

Text:
"""


def _jaro_winkler(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len_s1, len_s2 = len(s1), len(s2)
    if len_s1 == 0 or len_s2 == 0:
        return 0.0
    match_dist = max(len_s1, len_s2) // 2 - 1
    match_dist = max(0, match_dist)

    s1_matches = [False] * len_s1
    s2_matches = [False] * len_s2
    matches = 0
    transpositions = 0

    for i in range(len_s1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len_s2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    k = 0
    for i in range(len_s1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    jaro = (matches / len_s1 + matches / len_s2 + (matches - transpositions / 2) / matches) / 3

    prefix = 0
    for i in range(min(4, len_s1, len_s2)):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * 0.1 * (1 - jaro)


def _normalise_name(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^\w\s]", "", name.lower()).strip()
    return re.sub(r"\s+", " ", name)


def _tokenize(text: str) -> list[str]:
    clean = _normalise_name(text)
    return [tok for tok in clean.split() if len(tok) > 2 and tok not in STOPWORDS]


def _bucket_keys(norm: str) -> set[str]:
    tokens = norm.split()
    keys = set()
    if tokens:
        keys.add(tokens[0][:3])
        keys.add(tokens[-1][:3])
        keys.add("".join(token[0] for token in tokens[:3]))
    return {key for key in keys if key}


def _canonical_id(name: str, registry: dict[str, str], buckets: dict[str, set[str]]) -> str:
    norm = _normalise_name(name)
    if norm in ALIAS_MAP:
        return ALIAS_MAP[norm]

    best_score = 0.0
    best_key = None
    candidate_norms: set[str] = set()
    for key in _bucket_keys(norm):
        candidate_norms.update(buckets.get(key, set()))
    if not candidate_norms:
        candidate_norms = set(registry.keys())

    for existing_norm in candidate_norms:
        score = _jaro_winkler(norm, existing_norm)
        if score > best_score:
            best_score = score
            best_key = existing_norm

    if best_key and best_score >= MERGE_THRESHOLD:
        logger.debug("Merge '%s' -> '%s' (score=%.3f)", norm, best_key, best_score)
        return registry[best_key]

    canonical = re.sub(r"\s+", "_", norm)[:40]
    registry[norm] = canonical
    for key in _bucket_keys(norm):
        buckets.setdefault(key, set()).add(norm)
    return canonical


async def _extract_entities_relations(
    text: str,
    name_registry: dict[str, str],
    name_buckets: dict[str, set[str]],
) -> tuple[list[GraphEntity], list[GraphRelation]]:
    try:
        resp = await _llm.chat.completions.create(
            model=cfg.LLM_MODEL,
            messages=[{"role": "user", "content": EXTRACT_PROMPT + text[:1500]}],
            temperature=0.1,
            max_tokens=600,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
    except Exception as exc:
        logger.debug("LLM extraction failed: %s", exc)
        return [], []

    llm_id_to_canonical: dict[str, str] = {}
    entities: list[GraphEntity] = []
    for entity in data.get("entities", []):
        raw_name = entity.get("name", entity.get("id", "unknown"))
        canonical = _canonical_id(raw_name, name_registry, name_buckets)
        llm_id_to_canonical[entity.get("id", "")] = canonical
        entities.append(
            GraphEntity(
                id=canonical,
                name=raw_name,
                entity_type=entity.get("entity_type", "event"),
                description=entity.get("description", ""),
            )
        )

    relations: list[GraphRelation] = []
    for relation in data.get("relations", []):
        src = llm_id_to_canonical.get(relation.get("source_id", ""), relation.get("source_id", ""))
        tgt = llm_id_to_canonical.get(relation.get("target_id", ""), relation.get("target_id", ""))
        if src and tgt and src != tgt:
            relations.append(
                GraphRelation(
                    source_id=src,
                    target_id=tgt,
                    relation=relation.get("relation", "related_to"),
                )
            )
    return entities, relations


class GraphRAGBuilder:
    def __init__(self):
        self.graph: nx.DiGraph = nx.DiGraph()
        self._entity_registry: dict[str, GraphEntity] = {}
        self._name_registry: dict[str, str] = {}
        self._name_buckets: dict[str, set[str]] = {}
        self._news_by_id: dict[str, NewsItem] = {}
        self._processed_news_ids: set[str] = set()
        self._build_lock = asyncio.Lock()
        self._load_state()

    async def build(self, news_items: list[NewsItem], concurrency: int = 8) -> nx.DiGraph:
        async with self._build_lock:
            pending_items = [item for item in news_items if item.id not in self._processed_news_ids]
            if not pending_items:
                logger.info("GraphRAG: no new articles to merge; graph kept warm.")
                return self.graph

            logger.info(
                "GraphRAG: merging %d new articles into %d-node graph",
                len(pending_items),
                self.graph.number_of_nodes(),
            )

            semaphore = asyncio.Semaphore(concurrency)

            async def bounded_extract(item: NewsItem):
                async with semaphore:
                    text = f"{item.headline}. {item.body}"
                    ents, rels = await _extract_entities_relations(text, self._name_registry, self._name_buckets)
                    return item, ents, rels

            results = await asyncio.gather(
                *[bounded_extract(item) for item in pending_items],
                return_exceptions=True,
            )

            for result in results:
                if isinstance(result, Exception):
                    logger.debug("Extraction error: %s", result)
                    continue
                item, entities, relations = result
                self._news_by_id[item.id] = item
                self._processed_news_ids.add(item.id)
                self._merge_entities(entities, item)
                self._merge_relations(relations, item)

            self._weight_edges()
            logger.info(
                "GraphRAG: %d nodes, %d edges, %d processed articles",
                self.graph.number_of_nodes(),
                self.graph.number_of_edges(),
                len(self._processed_news_ids),
            )
            self._persist_state()
            return self.graph

    def query_event_context(self, keywords: list[str], hops: int = 2, max_seed_nodes: int = 8) -> dict:
        keyword_tokens = {_normalise_name(kw) for kw in keywords if kw}
        keyword_tokens.update(_tokenize(" ".join(keywords)))
        keyword_tokens = {tok for tok in keyword_tokens if tok and tok not in STOPWORDS}

        if not keyword_tokens:
            return self._empty_context()

        ranked_nodes: list[tuple[float, str]] = []
        for node_id, data in self.graph.nodes(data=True):
            node_tokens = set(_tokenize(f"{data.get('name', '')} {data.get('description', '')}"))
            overlap = keyword_tokens & node_tokens
            if not overlap:
                continue

            overlap_score = len(overlap) / max(len(keyword_tokens), 1)
            mention_score = math.log1p(float(data.get("mentions", 1))) / 6
            ranked_nodes.append((overlap_score + mention_score, node_id))

        if not ranked_nodes:
            return self._empty_context()

        ranked_nodes.sort(key=lambda item: item[0], reverse=True)
        seed_nodes = [node_id for _, node_id in ranked_nodes[:max_seed_nodes]]

        subgraph_nodes: set[str] = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(hops):
            next_frontier: set[str] = set()
            for node_id in frontier:
                next_frontier.update(self.graph.successors(node_id))
                next_frontier.update(self.graph.predecessors(node_id))
            subgraph_nodes.update(next_frontier)
            frontier = next_frontier

        subgraph = self.graph.subgraph(subgraph_nodes)
        sentiments = [
            self.graph.nodes[node_id].get("sentiment_weight", 0.0)
            for node_id in subgraph_nodes
            if node_id in self.graph.nodes
        ]
        avg_sent = sum(sentiments) / len(sentiments) if sentiments else 0.0

        edges = sorted(
            (
                {
                    "source": source,
                    "target": target,
                    "source_name": self.graph.nodes[source].get("name", source),
                    "target_name": self.graph.nodes[target].get("name", target),
                    "relation": data.get("relation", "related_to"),
                    "weight": data.get("weight", 1.0),
                    "news_ids": list(data.get("news_ids", [])),
                }
                for source, target, data in subgraph.edges(data=True)
            ),
            key=lambda item: item["weight"],
            reverse=True,
        )

        related_news_ids: list[str] = []
        seen_ids: set[str] = set()
        for node_id in subgraph_nodes:
            for news_id in self.graph.nodes[node_id].get("news_ids", []):
                if news_id not in seen_ids:
                    seen_ids.add(news_id)
                    related_news_ids.append(news_id)
        for edge in edges[:12]:
            for news_id in edge["news_ids"]:
                if news_id not in seen_ids:
                    seen_ids.add(news_id)
                    related_news_ids.append(news_id)

        articles = []
        for news_id in related_news_ids:
            item = self._news_by_id.get(news_id)
            if item is None:
                continue
            articles.append(
                {
                    "id": item.id,
                    "headline": item.headline,
                    "body": item.body[:280],
                    "source": item.source,
                    "published_at": item.published_at.isoformat(),
                    "sentiment": item.sentiment.value,
                    "sentiment_score": item.sentiment_score,
                }
            )
        articles.sort(key=lambda item: item["published_at"], reverse=True)
        articles = articles[:8]

        evidence_count = len(articles) + min(len(edges), 10)
        signal_strength = min(1.0, evidence_count / 12.0)

        return {
            "nodes": [
                {"id": node_id, **self.graph.nodes[node_id]}
                for node_id in subgraph_nodes
                if node_id in self.graph.nodes
            ],
            "edges": edges[:12],
            "edge_count": subgraph.number_of_edges(),
            "avg_sentiment": avg_sent,
            "signal_strength": signal_strength,
            "seed_nodes": seed_nodes,
            "articles": articles,
            "article_count": len(articles),
        }

    def _merge_entities(self, entities: list[GraphEntity], source_item: NewsItem):
        for entity in entities:
            if entity.id in self._entity_registry:
                existing = self._entity_registry[entity.id]
                existing.mentions += 1
                existing.sentiment_weight = (
                    existing.sentiment_weight * (existing.mentions - 1) + source_item.sentiment_score
                ) / existing.mentions
                if len(entity.description) > len(existing.description):
                    existing.description = entity.description
                if len(entity.name) > len(existing.name):
                    existing.name = entity.name
            else:
                entity.sentiment_weight = source_item.sentiment_score
                self._entity_registry[entity.id] = entity

            registry_entity = self._entity_registry[entity.id]
            news_ids = set(self.graph.nodes[entity.id].get("news_ids", [])) if self.graph.has_node(entity.id) else set()
            news_ids.add(source_item.id)

            self.graph.add_node(
                entity.id,
                name=registry_entity.name,
                entity_type=registry_entity.entity_type,
                description=registry_entity.description,
                sentiment_weight=registry_entity.sentiment_weight,
                mentions=registry_entity.mentions,
                news_ids=sorted(news_ids),
            )

    def _merge_relations(self, relations: list[GraphRelation], source_item: NewsItem):
        for relation in relations:
            if not (self.graph.has_node(relation.source_id) and self.graph.has_node(relation.target_id)):
                continue
            if self.graph.has_edge(relation.source_id, relation.target_id):
                self.graph[relation.source_id][relation.target_id]["weight"] += 1
                news_ids = set(self.graph[relation.source_id][relation.target_id].get("news_ids", []))
                news_ids.add(source_item.id)
                self.graph[relation.source_id][relation.target_id]["news_ids"] = sorted(news_ids)
            else:
                self.graph.add_edge(
                    relation.source_id,
                    relation.target_id,
                    relation=relation.relation,
                    weight=1.0,
                    news_ids=[source_item.id],
                )

    def _weight_edges(self):
        weights = [data["weight"] for _, _, data in self.graph.edges(data=True)]
        if not weights:
            return
        max_weight = max(weights)
        for source, target, data in self.graph.edges(data=True):
            self.graph[source][target]["weight_norm"] = data["weight"] / max_weight

    @staticmethod
    def _empty_context() -> dict:
        return {
            "nodes": [],
            "edges": [],
            "edge_count": 0,
            "avg_sentiment": 0.0,
            "signal_strength": 0.0,
            "seed_nodes": [],
            "articles": [],
            "article_count": 0,
        }

    def _load_state(self):
        try:
            if not cfg.GRAPH_STATE_PATH.exists():
                return
            raw = json.loads(cfg.GRAPH_STATE_PATH.read_text(encoding="utf-8"))
            if raw.get("format_version") != cfg.STATE_FORMAT_VERSION:
                logger.info("Ignoring stale graph state format version")
                return
            self._name_registry = {str(k): str(v) for k, v in raw.get("name_registry", {}).items()}
            self._rebuild_name_buckets()
            self._entity_registry = {
                entity_id: GraphEntity(**payload)
                for entity_id, payload in raw.get("entity_registry", {}).items()
            }
            self._news_by_id = {
                news_id: NewsItem(**payload)
                for news_id, payload in raw.get("news_by_id", {}).items()
            }
            self._processed_news_ids = set(raw.get("processed_news_ids", []))

            for node in raw.get("nodes", []):
                node_id = node["id"]
                attrs = node.get("attrs", {})
                self.graph.add_node(node_id, **attrs)
            for edge in raw.get("edges", []):
                self.graph.add_edge(edge["source"], edge["target"], **edge.get("attrs", {}))

            logger.info(
                "Loaded GraphRAG state: %d nodes, %d edges, %d articles",
                self.graph.number_of_nodes(),
                self.graph.number_of_edges(),
                len(self._processed_news_ids),
            )
        except Exception as exc:
            logger.warning("Could not load graph state: %s", exc)

    def _persist_state(self):
        try:
            cfg.STATE_DIR.mkdir(parents=True, exist_ok=True)
            self._prune_state()
            now = datetime.now(timezone.utc)
            payload = {
                "format_version": cfg.STATE_FORMAT_VERSION,
                "saved_at": now.isoformat(),
                "name_registry": self._name_registry,
                "entity_registry": {
                    entity_id: entity.model_dump(mode="json")
                    for entity_id, entity in self._entity_registry.items()
                },
                "news_by_id": {
                    news_id: item.model_dump(mode="json")
                    for news_id, item in self._news_by_id.items()
                },
                "processed_news_ids": sorted(self._processed_news_ids),
                "nodes": [
                    {"id": node_id, "attrs": dict(attrs)}
                    for node_id, attrs in self.graph.nodes(data=True)
                ],
                "edges": [
                    {"source": source, "target": target, "attrs": dict(attrs)}
                    for source, target, attrs in self.graph.edges(data=True)
                ],
            }
            cfg.GRAPH_STATE_PATH.write_text(
                json.dumps(payload, ensure_ascii=True, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not persist graph state: %s", exc)

    def _rebuild_name_buckets(self):
        buckets: dict[str, set[str]] = {}
        for norm in self._name_registry:
            for key in _bucket_keys(norm):
                buckets.setdefault(key, set()).add(norm)
        self._name_buckets = buckets

    def _prune_state(self):
        cutoff = datetime.now(timezone.utc) - timedelta(days=cfg.GRAPH_RETENTION_DAYS)
        stale_news_ids = {
            news_id
            for news_id, item in self._news_by_id.items()
            if (
                item.published_at.replace(tzinfo=timezone.utc)
                if item.published_at.tzinfo is None
                else item.published_at
            ) < cutoff
        }
        if not stale_news_ids:
            return

        for news_id in stale_news_ids:
            self._news_by_id.pop(news_id, None)
            self._processed_news_ids.discard(news_id)

        stale_nodes: list[str] = []
        for node_id, attrs in list(self.graph.nodes(data=True)):
            news_ids = [news_id for news_id in attrs.get("news_ids", []) if news_id not in stale_news_ids]
            if not news_ids:
                stale_nodes.append(node_id)
                continue
            self.graph.nodes[node_id]["news_ids"] = news_ids

        for source, target, attrs in list(self.graph.edges(data=True)):
            news_ids = [news_id for news_id in attrs.get("news_ids", []) if news_id not in stale_news_ids]
            if not news_ids:
                self.graph.remove_edge(source, target)
                continue
            self.graph[source][target]["news_ids"] = news_ids

        for node_id in stale_nodes:
            if self.graph.has_node(node_id):
                self.graph.remove_node(node_id)
            self._entity_registry.pop(node_id, None)
