"""Agent framework for DEGLC++ multi-agent system.

Each agent wraps a backbone LLM and is equipped with:
  - A communication router (shared or per-agent)
  - A latent codec (shared)
  - An audit head (shared)

Agents communicate over a message bus where each turn,
the router decides the communication mode for each directed edge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn

from deglc_pp.router.communication_router import CommMode, CommunicationRouter, RouterConfig
from deglc_pp.latent_codec.codec import LatentCodec, LatentCodecConfig
from deglc_pp.audit.audit_head import AuditHead, AuditHeadConfig
from deglc_pp.backbones.loader import BackboneWrapper, BackboneConfig

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A communication message between agents."""
    sender_id: int
    receiver_id: int
    mode: CommMode
    text: Optional[str] = None
    latent_packet: Optional[torch.Tensor] = None
    audit_text: Optional[str] = None
    tokens_used: int = 0
    latent_bytes: int = 0
    turn: int = 0


@dataclass
class AgentConfig:
    """Configuration for a single agent."""
    agent_id: int = 0
    role_id: int = 0
    role_name: str = "assistant"
    backbone_config: Optional[BackboneConfig] = None
    max_tokens_per_turn: int = 512
    system_prompt: str = "You are a helpful assistant working in a team."


@dataclass
class MultiAgentConfig:
    """Configuration for the multi-agent system."""
    num_agents: int = 3
    backbone_key: str = "llama-3.1-8b"
    backbone_config: Optional[BackboneConfig] = None
    shared_backbone: bool = True
    max_turns: int = 5
    total_token_budget: int = 4096
    # Router
    router_config: RouterConfig = field(default_factory=RouterConfig)
    # Codec
    codec_config: LatentCodecConfig = field(default_factory=LatentCodecConfig)
    # Audit
    audit_config: AuditHeadConfig = field(default_factory=AuditHeadConfig)
    # Agent roles
    role_names: list[str] = field(default_factory=lambda: ["lead", "critic", "synthesizer"])
    system_prompts: list[str] = field(default_factory=lambda: [
        "You are the lead agent. Analyze the task and propose a step-by-step solution. Think carefully before answering.",
        "You are the critic agent. Review the approach, verify correctness, and suggest improvements.",
        "You are the synthesizer agent. Combine all insights into a clear, direct final answer. For yes/no or multiple-choice questions, state 'The answer is X'. For math, put your answer in \\boxed{}. For code, provide clean Python in a ```python code block.",
    ])


class Agent(nn.Module):
    """A single agent in the DEGLC++ multi-agent system.

    Each agent has its own backbone (or shares one), and maintains
    state across communication turns including reward history.
    """

    def __init__(self, config: AgentConfig, backbone: BackboneWrapper):
        super().__init__()
        self.config = config
        self.backbone = backbone

        # Agent state
        self.reward_history: list[float] = []
        self.tokens_used: int = 0
        self.conversation_history: list[dict] = []

    def reset(self):
        """Reset agent state for a new episode."""
        self.reward_history = []
        self.tokens_used = 0
        self.conversation_history = []

    def get_reward_stats(self) -> tuple[float, float]:
        """Get mean and std of recent reward history."""
        if len(self.reward_history) == 0:
            return 0.0, 0.0
        recent = self.reward_history[-10:]  # Last 10 rewards
        mean = sum(recent) / len(recent)
        if len(recent) < 2:
            return mean, 0.0
        std = (sum((r - mean) ** 2 for r in recent) / (len(recent) - 1)) ** 0.5
        return mean, std

    def get_remaining_budget_fraction(self, total_budget: int) -> float:
        """Get remaining token budget as fraction of total."""
        return max(0.0, 1.0 - self.tokens_used / max(1, total_budget))

    def build_prompt(
        self,
        task: str,
        incoming_messages: list[Message],
        turn: int,
    ) -> str:
        """Build the prompt for this agent incorporating received messages."""
        parts = [f"System: {self.config.system_prompt}\n"]

        # Add conversation history
        for msg in self.conversation_history:
            parts.append(f"{msg['role']}: {msg['content']}\n")

        # Add incoming messages for this turn
        for msg in incoming_messages:
            if msg.mode == CommMode.TEXT and msg.text:
                parts.append(f"[Agent {msg.sender_id} says]: {msg.text}\n")
            elif msg.mode == CommMode.HYBRID and msg.text:
                parts.append(f"[Agent {msg.sender_id} communicates (with explanation)]: {msg.text}\n")
            elif msg.mode == CommMode.LATENT:
                parts.append(f"[Agent {msg.sender_id} sends latent signal]\n")
            # SILENT: no message added

        # Always include the task (not just turn 0)
        parts.append(f"Task: {task}\n")
        parts.append(f"Your response (turn {turn + 1}):")

        return "".join(parts)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        """Forward pass through backbone, extracting features for router."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        return outputs

    @torch.no_grad()
    def generate_response(
        self,
        task: str,
        incoming_messages: list[Message],
        turn: int,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> tuple[str, dict]:
        """Generate a text response and extract features."""
        prompt = self.build_prompt(task, incoming_messages, turn)

        # Tokenize
        encoded = self.backbone.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=self.backbone.config.max_length,
        ).to(next(self.backbone.parameters()).device)

        # Forward pass for features
        fwd_outputs = self.backbone(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )

        # Generate text
        new_tokens, texts = self.backbone.generate_text(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            max_new_tokens=max_new_tokens,
            **kwargs,
        )

        response_text = texts[0] if texts else ""
        self.tokens_used += new_tokens.shape[1]
        self.conversation_history.append({"role": "assistant", "content": response_text})

        features = {
            "entropy": fwd_outputs["entropy"],
            "logit_margin": fwd_outputs["logit_margin"],
            "hidden_norm": fwd_outputs["hidden_norm"],
            "hidden_states": fwd_outputs["hidden_states"],
        }

        return response_text, features


class MultiAgentSystem(nn.Module):
    """Complete DEGLC++ multi-agent system.

    Manages multiple agents, a shared communication router, latent codec,
    and audit head. Orchestrates multi-turn communication with learned
    routing decisions.
    """

    def __init__(self, config: MultiAgentConfig):
        super().__init__()
        self.config = config

        # Create backbone(s)
        if config.backbone_config is not None:
            backbone_cfg = config.backbone_config
        else:
            backbone_cfg = BackboneConfig(model_key=config.backbone_key)
        if config.shared_backbone:
            self.shared_backbone = BackboneWrapper(backbone_cfg)
            backbones = [self.shared_backbone] * config.num_agents
        else:
            backbones = [BackboneWrapper(backbone_cfg) for _ in range(config.num_agents)]
            self.backbones = nn.ModuleList([b for b in backbones])
            self.shared_backbone = backbones[0]  # Reference

        # Create agents
        self.agents = nn.ModuleList()
        for i in range(config.num_agents):
            agent_cfg = AgentConfig(
                agent_id=i,
                role_id=i,
                role_name=config.role_names[i] if i < len(config.role_names) else f"agent_{i}",
                system_prompt=config.system_prompts[i] if i < len(config.system_prompts) else "",
            )
            self.agents.append(Agent(agent_cfg, backbones[i]))

        # Communication router (shared across all edges)
        hidden_dim = self.shared_backbone.get_hidden_dim()
        config.router_config.max_agents = max(config.router_config.max_agents, config.num_agents)

        self.router = CommunicationRouter(config.router_config)

        # Latent codec
        config.codec_config.hidden_dim = hidden_dim
        self.codec = LatentCodec(config.codec_config)

        # Audit head
        config.audit_config.hidden_dim = hidden_dim
        config.audit_config.vocab_size = self.shared_backbone.tokenizer.vocab_size
        self.audit_head = AuditHead(config.audit_config)

        logger.info(
            f"MultiAgentSystem initialized: {config.num_agents} agents, "
            f"backbone={config.backbone_key}, shared={config.shared_backbone}"
        )

    def reset_all(self):
        """Reset all agents for a new episode."""
        for agent in self.agents:
            agent.reset()

    def get_router_features(
        self,
        agent: Agent,
        features: dict,
        turn: int,
        sender_id: int,
        receiver_id: int,
    ) -> dict:
        """Prepare features for the communication router.

        Returns dict of tensors ready for the router's forward method.
        """
        device = features["entropy"].device
        B = features["entropy"].shape[0]

        # Hidden norm statistics across captured layers
        norms = []
        for layer_idx, h in features["hidden_states"].items():
            norms.append(h[:, -1, :].norm(dim=-1).to(device))
        if norms:
            norms_t = torch.stack(norms, dim=0)
            norm_mean = norms_t.mean(dim=0)
            norm_std = norms_t.std(dim=0) if len(norms) > 1 else torch.zeros_like(norm_mean)
        else:
            norm_mean = features["hidden_norm"].to(device)
            norm_std = torch.zeros_like(norm_mean)

        # Reward stats
        r_mean, r_std = agent.get_reward_stats()
        budget_frac = agent.get_remaining_budget_fraction(self.config.total_token_budget)

        return {
            "entropy": features["entropy"],
            "logit_margin": features["logit_margin"],
            "hidden_norm_mean": norm_mean,
            "hidden_norm_std": norm_std,
            "timestep": torch.full((B,), turn / max(1, self.config.max_turns), device=device),
            "role_ids": torch.full((B,), agent.config.role_id, dtype=torch.long, device=device),
            "remaining_budget": torch.full((B,), budget_frac, device=device),
            "reward_mean": torch.full((B,), r_mean, device=device),
            "reward_std": torch.full((B,), r_std, device=device),
            "sender_ids": torch.full((B,), sender_id, dtype=torch.long, device=device),
            "receiver_ids": torch.full((B,), receiver_id, dtype=torch.long, device=device),
        }

    def execute_communication_step(
        self,
        sender: Agent,
        receiver: Agent,
        features: dict,
        turn: int,
        response_text: str,
    ) -> tuple[Message, dict]:
        """Execute one communication step between two agents.

        1. Router selects communication mode
        2. Depending on mode, prepare text/latent/hybrid message
        3. If latent, encode hidden states and optionally generate audit text

        Returns:
            (message, routing_info) tuple
        """
        sender_id = sender.config.agent_id
        receiver_id = receiver.config.agent_id

        # Get router features
        router_features = self.get_router_features(
            sender, features, turn, sender_id, receiver_id
        )

        # Route
        routing = self.router(**router_features)
        mode_id = routing["mode_ids"][0].item()
        mode = CommMode(mode_id)

        # Build message based on mode
        msg = Message(
            sender_id=sender_id,
            receiver_id=receiver_id,
            mode=mode,
            turn=turn,
        )

        if mode == CommMode.SILENT:
            pass  # No communication

        elif mode == CommMode.TEXT:
            msg.text = response_text
            msg.tokens_used = len(response_text.split())  # Approximate

        elif mode == CommMode.LATENT:
            latent = self.codec.encode(features["hidden_states"])
            msg.latent_packet = latent
            msg.latent_bytes = self.codec.get_latent_bytes(latent)

        elif mode == CommMode.HYBRID:
            latent = self.codec.encode(features["hidden_states"])
            msg.latent_packet = latent
            msg.latent_bytes = self.codec.get_latent_bytes(latent)

            # Generate audit text for the latent message
            audit_out = self.audit_head(latent)
            audit_ids = audit_out["generated_ids"]
            audit_text = sender.backbone.tokenizer.batch_decode(
                audit_ids, skip_special_tokens=True
            )
            msg.audit_text = audit_text[0] if audit_text else ""
            msg.text = msg.audit_text  # Use audit as the text component
            msg.tokens_used = audit_ids.shape[1]

        return msg, routing

    def run_episode(
        self,
        task: str,
        max_turns: Optional[int] = None,
        max_new_tokens: int = 256,
    ) -> dict:
        """Run a complete multi-agent episode.

        Returns dict with:
            - final_response: str
            - all_messages: list of Message
            - routing_decisions: list of routing dicts
            - total_tokens: int
            - total_latent_bytes: int
            - num_comm_events: int
        """
        max_turns = max_turns or self.config.max_turns
        self.reset_all()

        all_messages = []
        all_routings = []
        total_tokens = 0
        total_latent_bytes = 0

        for turn in range(max_turns):
            turn_messages = []

            for i, sender in enumerate(self.agents):
                # Get incoming messages for this agent from previous turn
                incoming = [m for m in all_messages if m.receiver_id == i and m.turn == turn - 1]

                # Generate response
                response_text, features = sender.generate_response(
                    task, incoming, turn, max_new_tokens=max_new_tokens
                )
                total_tokens += sender.tokens_used - sum(
                    m.tokens_used for m in all_messages if m.sender_id == i
                )

                # Send to other agents
                for j, receiver in enumerate(self.agents):
                    if i == j:
                        continue

                    msg, routing = self.execute_communication_step(
                        sender, receiver, features, turn, response_text
                    )
                    turn_messages.append(msg)
                    all_routings.append(routing)
                    total_latent_bytes += msg.latent_bytes

            all_messages.extend(turn_messages)

        # Final response from synthesizer (last agent)
        final_agent = self.agents[-1]
        incoming = [m for m in all_messages if m.receiver_id == final_agent.config.agent_id
                     and m.turn == max_turns - 1]
        final_response, _ = final_agent.generate_response(
            task, incoming, max_turns, max_new_tokens=max_new_tokens
        )

        num_comm_events = sum(1 for m in all_messages if m.mode != CommMode.SILENT)

        return {
            "final_response": final_response,
            "all_messages": all_messages,
            "routing_decisions": all_routings,
            "total_tokens": total_tokens,
            "total_latent_bytes": total_latent_bytes,
            "num_comm_events": num_comm_events,
        }

    def get_trainable_params(self) -> list[nn.Parameter]:
        """Get only the trainable parameters (router, codec, audit head, LoRA)."""
        params = []
        params.extend(self.router.parameters())
        params.extend(self.codec.parameters())
        params.extend(self.audit_head.parameters())

        # LoRA parameters from backbone(s)
        if self.config.shared_backbone:
            for p in self.shared_backbone.parameters():
                if p.requires_grad:
                    params.append(p)
        else:
            for backbone in self.backbones:
                for p in backbone.parameters():
                    if p.requires_grad:
                        params.append(p)

        return params

    def compute_reward(
        self,
        task_success: float,
        comm_cost: float,
        latency_proxy: float,
        faithfulness_score: float = 0.0,
        has_latent: bool = False,
        weights: Optional[dict] = None,
    ) -> float:
        """Compute the composite reward.

        R = task_success - w_comm * comm_cost - w_latency * latency_proxy
            + w_faith * faithfulness_score (if latent used)

        Args:
            task_success: Task-specific success metric [0, 1]
            comm_cost: Communication cost
            latency_proxy: Proxy for inference latency
            faithfulness_score: Audit text faithfulness [0, 1]
            has_latent: Whether latent communication was used
            weights: Override default weights

        Returns:
            Scalar reward
        """
        w = weights or {
            "comm": 0.05,
            "latency": 0.02,
            "faithfulness": 0.05,
        }

        reward = task_success
        reward -= w["comm"] * comm_cost
        reward -= w["latency"] * latency_proxy

        if has_latent and faithfulness_score > 0:
            reward += w["faithfulness"] * faithfulness_score

        return reward
