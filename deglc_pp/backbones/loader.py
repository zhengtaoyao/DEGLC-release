"""Backbone model loading and LoRA configuration for DEGLC++.

Supports Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct with optional LoRA adapters,
gradient checkpointing, and mixed-precision inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)

# Supported backbone configurations
BACKBONE_REGISTRY = {
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen-2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
}

# Default layers to extract hidden states from (for latent codec)
DEFAULT_EXPORT_LAYERS = {
    "llama-3.1-8b": [8, 16, 24, 31],
    "qwen-2.5-7b": [7, 14, 21, 27],
}


@dataclass
class BackboneConfig:
    """Configuration for loading a backbone model."""
    model_key: str = "llama-3.1-8b"
    model_name_or_path: Optional[str] = None  # Override registry
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    use_gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    export_layers: Optional[list[int]] = None
    trust_remote_code: bool = True
    attn_implementation: str = "flash_attention_2"
    max_length: int = 4096
    device_map: str = "auto"


class BackboneWrapper(nn.Module):
    """Wraps a HuggingFace causal LM with hooks for hidden state extraction.

    This module:
    1. Loads the backbone (optionally quantized)
    2. Applies LoRA adapters if configured
    3. Registers forward hooks to capture hidden states from specified layers
    4. Provides methods for feature extraction used by the communication router
    """

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = config
        self.model_name = config.model_name_or_path or BACKBONE_REGISTRY[config.model_key]

        # Determine export layers
        self.export_layers = config.export_layers or DEFAULT_EXPORT_LAYERS.get(
            config.model_key, [8, 16, 24]
        )

        # Storage for captured hidden states
        self._captured_hidden_states: dict[int, torch.Tensor] = {}
        self._hooks: list = []

        # Load tokenizer
        self.tokenizer = self._load_tokenizer()

        # Load model
        self.model = self._load_model()

        # Register hidden-state extraction hooks
        self._register_hooks()

        logger.info(
            f"Loaded backbone {self.model_name} | LoRA={config.use_lora} | "
            f"Export layers={self.export_layers} | dtype={config.dtype}"
        )

    def _load_tokenizer(self) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.config.trust_remote_code,
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        return tokenizer

    def _load_model(self) -> PreTrainedModel:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.config.dtype, torch.bfloat16)

        quantization_config = None
        if self.config.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.config.load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code,
            attn_implementation=self.config.attn_implementation,
            output_hidden_states=True,
        )

        if self.config.use_gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        if quantization_config is not None:
            model = prepare_model_for_kbit_training(model)

        if self.config.use_lora:
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
                bias="none",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        return model

    def _get_transformer_layers(self) -> nn.ModuleList:
        """Get the transformer layer list from the model."""
        # Handle different model architectures
        if hasattr(self.model, "base_model"):
            inner = self.model.base_model.model
        else:
            inner = self.model

        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers
        elif hasattr(inner, "transformer") and hasattr(inner.transformer, "h"):
            return inner.transformer.h
        else:
            raise ValueError(f"Cannot find transformer layers in {type(inner)}")

    def _register_hooks(self):
        """Register forward hooks on specified transformer layers to capture hidden states."""
        layers = self._get_transformer_layers()

        for layer_idx in self.export_layers:
            if layer_idx >= len(layers):
                logger.warning(f"Layer {layer_idx} exceeds model depth {len(layers)}, skipping")
                continue

            def make_hook(idx):
                def hook_fn(module, input, output):
                    # output is typically (hidden_states, ...) or a tuple
                    if isinstance(output, tuple):
                        self._captured_hidden_states[idx] = output[0].detach()
                    else:
                        self._captured_hidden_states[idx] = output.detach()
                return hook_fn

            h = layers[layer_idx].register_forward_hook(make_hook(layer_idx))
            self._hooks.append(h)

    def clear_captured_states(self):
        """Clear cached hidden states."""
        self._captured_hidden_states.clear()

    def get_captured_hidden_states(self) -> dict[int, torch.Tensor]:
        """Return hidden states captured during the last forward pass."""
        return dict(self._captured_hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        """Forward pass that also captures hidden states for latent codec.

        Returns dict with:
            - logits: (B, T, V) output logits
            - hidden_states: dict mapping layer_idx -> (B, T, D) hidden states
            - entropy: (B,) next-token entropy of last position
            - logit_margin: (B,) top-1 minus top-2 logit at last position
            - hidden_norm: (B,) L2 norm of final hidden state at last position
        """
        self.clear_captured_states()

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )

        logits = outputs.logits  # (B, T, V)

        # Compute router features from last token position
        last_logits = logits[:, -1, :]  # (B, V)

        # Next-token entropy
        probs = torch.softmax(last_logits, dim=-1)
        log_probs = torch.log_softmax(last_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)  # (B,)

        # Top-1 / Top-2 logit margin
        top2_vals, _ = torch.topk(last_logits, k=2, dim=-1)
        logit_margin = top2_vals[:, 0] - top2_vals[:, 1]  # (B,)

        # Hidden-state norm from final layer
        if outputs.hidden_states is not None:
            final_hidden = outputs.hidden_states[-1]  # (B, T, D)
            hidden_norm = final_hidden[:, -1, :].norm(dim=-1)  # (B,)
        else:
            hidden_norm = torch.zeros(logits.size(0), device=logits.device)

        return {
            "logits": logits,
            "hidden_states": self.get_captured_hidden_states(),
            "all_hidden_states": outputs.hidden_states,
            "entropy": entropy,
            "logit_margin": logit_margin,
            "hidden_norm": hidden_norm,
        }

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> tuple[torch.Tensor, str]:
        """Generate text tokens and decode."""
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            **kwargs,
        )
        # Decode only newly generated tokens
        new_tokens = outputs[:, input_ids.shape[1]:]
        text = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return new_tokens, text

    def get_hidden_dim(self) -> int:
        """Return the hidden dimension of the backbone."""
        if hasattr(self.model.config, "hidden_size"):
            return self.model.config.hidden_size
        return 4096  # fallback

    def get_num_layers(self) -> int:
        """Return the number of transformer layers."""
        if hasattr(self.model.config, "num_hidden_layers"):
            return self.model.config.num_hidden_layers
        return 32

    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def load_backbone(config: BackboneConfig) -> BackboneWrapper:
    """Factory function to create a BackboneWrapper from config."""
    return BackboneWrapper(config)
