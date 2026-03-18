"""
agents/simulation.py - OASIS-style multi-agent simulation.

Agents reason from retrieved evidence, not live market odds, so the simulation
remains an independent model.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import random
from dataclasses import dataclass, field
from typing import Optional

from openai import AsyncOpenAI

from config import cfg

logger = logging.getLogger(__name__)

_llm = AsyncOpenAI(api_key=cfg.LLM_API_KEY, base_url=cfg.LLM_BASE_URL)

PERSONAS = [
    ("hawk_trader", "Aggressive momentum trader. Trusts price signals. Skeptical of central banks.", +8),
    ("dove_economist", "Academic economist. Trusts models. Believes in data-driven policy.", -5),
    ("geo_analyst", "Geopolitical risk analyst. Focuses on tail risks and regime changes.", -3),
    ("retail_investor", "Regular investor. Follows media narratives. Prone to recency bias.", +2),
    ("quant_fund", "Quantitative hedge fund. Relies on statistical models.", +4),
    ("policy_insider", "Former government official. Understands regulatory dynamics.", -6),
    ("crypto_native", "DeFi-native. Prediction market veteran. Contrarian by default.", +12),
    ("journalist", "Financial journalist. Aggregates expert opinions. Center-weighted.", 0),
]


@dataclass
class Community:
    id: int
    name: str
    bias: float
    trust: float
    members: list["Agent"] = field(default_factory=list)


COMMUNITY_TEMPLATES = [
    ("bulls", +12.0, 0.14),
    ("bears", -10.0, 0.14),
    ("centrists", 0.0, 0.10),
    ("contrarians", -15.0, 0.12),
    ("insiders", +5.0, 0.16),
]
CROSS_COMMUNITY_WEIGHT = 0.02


@dataclass
class Agent:
    agent_id: str
    persona_name: str
    persona_desc: str
    persona_bias: float
    community: Optional["Community"] = None
    memory: list[str] = field(default_factory=list)
    current_belief: float = 50.0
    confidence: float = 0.5

    def system_prompt(self) -> str:
        return (
            f"You are {self.persona_name}: {self.persona_desc}\n"
            "You are participating in a prediction market discussion.\n"
            "Reason from the supplied evidence only.\n"
            "Always be concise (<=3 sentences). Stay in character."
        )

    def update_belief(self, new_belief: float, new_confidence: float):
        alpha = new_confidence * 0.4
        self.current_belief = self.current_belief * (1 - alpha) + new_belief * alpha
        self.confidence = (self.confidence + new_confidence) / 2
        self.current_belief = max(2.0, min(98.0, self.current_belief))

    def social_update(self, community_avg: float, global_avg: float):
        within_weight = self.community.trust if self.community else 0.08
        drift_within = (community_avg - self.current_belief) * within_weight
        drift_cross = (global_avg - self.current_belief) * CROSS_COMMUNITY_WEIGHT
        self.current_belief = max(2.0, min(98.0, self.current_belief + drift_within + drift_cross))


class AgentSimulation:
    def __init__(self, n_agents: int = None, n_rounds: int = None):
        self.n_agents = n_agents or cfg.OASIS_AGENTS
        self.n_rounds = n_rounds or cfg.OASIS_ROUNDS

    def _create_agents_with_communities(self, baseline: float = 50.0, n_agents: int | None = None) -> tuple[list[Agent], list[Community]]:
        target_agents = n_agents or self.n_agents
        communities = [
            Community(id=index, name=template[0], bias=template[1], trust=template[2])
            for index, template in enumerate(COMMUNITY_TEMPLATES)
        ]

        agents: list[Agent] = []
        for index in range(target_agents):
            persona_name, persona_desc, persona_bias = random.choice(PERSONAS)
            community = communities[index % len(communities)]
            noise = random.gauss(0, 8)
            initial_belief = max(
                2.0,
                min(98.0, baseline + persona_bias + community.bias * 0.4 + noise),
            )
            agent = Agent(
                agent_id=f"agent_{index:04d}",
                persona_name=persona_name,
                persona_desc=persona_desc,
                persona_bias=persona_bias,
                community=community,
                current_belief=initial_belief,
                confidence=random.uniform(0.4, 0.9),
            )
            community.members.append(agent)
            agents.append(agent)

        return agents, communities

    def _budget_for_event(self, event_type: str, evidence_strength: float) -> tuple[int, int, int]:
        event_weight = {
            "economics": 1.0,
            "politics": 1.0,
            "crypto": 0.8,
            "regulation": 0.75,
            "geopolitics": 0.8,
            "sports": 0.45,
            "generic": 0.6,
        }.get(event_type, 0.6)
        scale = max(0.35, min(1.0, 0.4 + 0.6 * evidence_strength)) * event_weight
        n_agents = max(cfg.OASIS_MIN_AGENTS, int(self.n_agents * scale))
        n_rounds = max(cfg.OASIS_MIN_ROUNDS, int(self.n_rounds * scale))
        llm_sample_size = min(6, max(3, n_agents // 20))
        return n_agents, n_rounds, llm_sample_size

    async def run(self, event_question: str, context_summary: str, event_type: str = "generic", evidence_strength: float = 0.0) -> dict:
        n_agents, n_rounds, llm_sample_size = self._budget_for_event(event_type, evidence_strength)
        logger.info(
            "OASIS sim: %d agents / %d communities / %d rounds / type=%s / evidence=%.2f",
            n_agents,
            len(COMMUNITY_TEMPLATES),
            n_rounds,
            event_type,
            evidence_strength,
        )

        agents, communities = self._create_agents_with_communities(n_agents=n_agents)
        conversation_log: list[str] = []

        for round_num in range(n_rounds):
            spokespeople: list[Agent] = []
            per_community = max(1, llm_sample_size // len(communities))
            for community in communities:
                if community.members:
                    spokespeople.extend(
                        random.sample(community.members, min(per_community, len(community.members)))
                    )

            remaining = [agent for agent in agents if agent not in spokespeople]
            if remaining and len(spokespeople) < llm_sample_size:
                spokespeople += random.sample(
                    remaining,
                    min(llm_sample_size - len(spokespeople), len(remaining)),
                )

            round_beliefs = await asyncio.gather(
                *[
                    self._agent_reason(agent, event_question, context_summary, conversation_log)
                    for agent in spokespeople
                ],
                return_exceptions=True,
            )

            for agent, result in zip(spokespeople, round_beliefs):
                if isinstance(result, dict):
                    agent.update_belief(result["belief"], result["confidence"])
                    conversation_log.append(
                        f"[{agent.persona_name}/{agent.community.name}] "
                        f"P={result['belief']:.0f}%: {result['argument']}"
                    )
                    if len(conversation_log) > 24:
                        conversation_log.pop(0)

            global_avg = sum(agent.current_belief for agent in agents) / len(agents)
            for community in communities:
                if not community.members:
                    continue
                community_avg = sum(agent.current_belief for agent in community.members) / len(community.members)
                for agent in community.members:
                    if agent not in spokespeople:
                        agent.social_update(community_avg, global_avg)

            if (round_num + 1) % 5 == 0:
                avg = sum(agent.current_belief for agent in agents) / len(agents)
                community_avgs = {
                    community.name: f"{sum(agent.current_belief for agent in community.members) / max(len(community.members), 1):.1f}%"
                    for community in communities if community.members
                }
                logger.debug(
                    "Round %d/%d: global=%.1f%% communities=%s",
                    round_num + 1,
                    n_rounds,
                    avg,
                    community_avgs,
                )

        beliefs = [agent.current_belief for agent in agents]
        confidences = [agent.confidence for agent in agents]
        final_prob = sum(beliefs) / len(beliefs)
        final_conf = sum(confidences) / len(confidences)
        consensus_fraction = sum(1 for belief in beliefs if abs(belief - final_prob) < 10) / len(agents)

        mean = final_prob
        variance = sum((belief - mean) ** 2 for belief in beliefs) / len(beliefs)
        polarisation = math.sqrt(variance)

        reasoning = await self._summarise_discussion(
            event_question,
            final_prob,
            conversation_log[-10:],
            polarisation,
        )

        return {
            "ai_probability": round(final_prob, 1),
            "confidence": round(final_conf, 3),
            "agent_consensus": round(consensus_fraction, 3),
            "polarisation": round(polarisation, 1),
            "reasoning_summary": reasoning,
            "n_agents": n_agents,
            "n_rounds": n_rounds,
        }

    async def _agent_reason(self, agent: Agent, question: str, context: str, log: list[str]) -> dict:
        recent_log = "\n".join(log[-4:]) if log else "No prior discussion yet."
        prompt = (
            f"Event: {question}\n\n"
            f"Evidence:\n{context[:2200]}\n\n"
            f"Recent discussion:\n{recent_log}\n\n"
            f"Your current estimate: {agent.current_belief:.0f}%\n\n"
            "Update your probability estimate (0-100) and give a one-sentence argument.\n"
            'Respond ONLY with valid JSON: {"belief": <number>, "confidence": <0.0-1.0>, "argument": "<one sentence>"}'
        )
        try:
            resp = await _llm.chat.completions.create(
                model=cfg.LLM_MODEL,
                messages=[
                    {"role": "system", "content": agent.system_prompt()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=120,
            )
            raw = resp.choices[0].message.content.strip()
            return json.loads(raw)
        except Exception as exc:
            logger.debug("Agent %s LLM error: %s", agent.agent_id, exc)
            return {
                "belief": agent.current_belief,
                "confidence": agent.confidence,
                "argument": "No update.",
            }

    async def _summarise_discussion(
        self,
        question: str,
        final_prob: float,
        log: list[str],
        polarisation: float,
    ) -> str:
        log_text = "\n".join(log) or "No log."
        polarity_note = (
            f"Note: agent beliefs were highly polarised (sigma={polarisation:.1f}pp), suggesting genuine uncertainty."
            if polarisation > 15
            else f"Agents converged relatively tightly (sigma={polarisation:.1f}pp)."
        )
        prompt = (
            f"Summarise in 2-3 sentences why the agent ensemble settled on {final_prob:.0f}% probability "
            f"for: '{question}'.\n{polarity_note}\n\nDiscussion snippet:\n{log_text}"
        )
        try:
            resp = await _llm.chat.completions.create(
                model=cfg.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=160,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return (
                f"Agents converged to {final_prob:.0f}% after discussion rounds "
                f"(polarisation sigma={polarisation:.1f}pp)."
            )
