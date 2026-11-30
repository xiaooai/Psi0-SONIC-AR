"""Continuous, causal action prediction with read-only observation conditioning."""

import torch
from torch import nn
from torch.nn import functional as F


class _CausalActionLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.self_out = nn.Linear(hidden_dim, hidden_dim)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.cross_q = nn.Linear(hidden_dim, hidden_dim)
        self.cross_kv = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.cross_out = nn.Linear(hidden_dim, hidden_dim)
        self.ff_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = tokens.shape
        return tokens.reshape(batch_size, length, self.num_heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def _merge_heads(tokens: torch.Tensor) -> torch.Tensor:
        return tokens.transpose(1, 2).flatten(2)

    def project_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key, value = self.cross_kv(memory).chunk(2, dim=-1)
        return self._split_heads(key), self._split_heads(value)

    def _project_actions(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query, key, value = self.self_qkv(self.self_norm(hidden)).chunk(3, dim=-1)
        return self._split_heads(query), self._split_heads(key), self._split_heads(value)

    def _condition_output(
        self,
        hidden: torch.Tensor,
        attended_actions: torch.Tensor,
        memory_kv: tuple[torch.Tensor, torch.Tensor],
        memory_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = hidden + self.dropout(self.self_out(self._merge_heads(attended_actions)))
        query = self._split_heads(self.cross_q(self.cross_norm(hidden)))
        memory_key, memory_value = memory_kv
        attended_memory = F.scaled_dot_product_attention(
            query,
            memory_key,
            memory_value,
            attn_mask=memory_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        hidden = hidden + self.dropout(self.cross_out(self._merge_heads(attended_memory)))
        return hidden + self.dropout(self.feedforward(self.ff_norm(hidden)))

    def forward(self, hidden: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        query, key, value = self._project_actions(hidden)
        attended_actions = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )
        return self._condition_output(hidden, attended_actions, self.project_memory(memory), memory_mask)

    def advance(
        self,
        hidden: torch.Tensor,
        memory_kv: tuple[torch.Tensor, torch.Tensor],
        memory_mask: torch.Tensor,
        action_kv: tuple[torch.Tensor, torch.Tensor] | None,
        offset: int,
        horizon: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        query, key, value = self._project_actions(hidden)
        if action_kv is None:
            shape = (key.shape[0], self.num_heads, horizon, self.head_dim)
            action_kv = key.new_empty(shape), value.new_empty(shape)
        cached_key, cached_value = action_kv
        end = offset + hidden.shape[1]
        cached_key[:, :, offset:end].copy_(key)
        cached_value[:, :, offset:end].copy_(value)

        # Prefill sees a full causal sequence. Later queries see a single token and its cache.
        attended_actions = F.scaled_dot_product_attention(
            query,
            cached_key[:, :, :end],
            cached_value[:, :, :end],
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=offset == 0,
        )
        return self._condition_output(hidden, attended_actions, memory_kv, memory_mask), action_kv


class ContinuousARActionDecoder(nn.Module):
    def __init__(
        self,
        action_dim: int,
        state_dim: int,
        vlm_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        max_horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or hidden_dim <= 0 or hidden_dim % num_heads:
            raise ValueError("The action decoder hidden dimension must be divisible by its number of heads")
        if num_layers <= 0 or max_horizon <= 0:
            raise ValueError("The action decoder needs a positive layer count and horizon")
        self.action_in = nn.Linear(action_dim, hidden_dim)
        self.vlm_in = nn.Linear(vlm_dim, hidden_dim)
        self.state_in = nn.Linear(state_dim, hidden_dim)
        self.bos = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.positions = nn.Parameter(torch.empty(1, max_horizon, hidden_dim))
        nn.init.normal_(self.bos, std=0.02)
        nn.init.normal_(self.positions, std=0.02)

        self.layers = nn.ModuleList(
            _CausalActionLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        )
        self.action_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, action_dim),
        )

    def encode_condition(
        self,
        vlm_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the VLM prompt and robot states into fixed cross-attention memory."""
        prompt = self.vlm_in(vlm_hidden_states.to(dtype=self.vlm_in.weight.dtype))
        state_tokens = self.state_in(states.to(dtype=self.state_in.weight.dtype))
        memory = torch.cat((prompt, state_tokens), dim=1)

        prompt_padding = ~attention_mask.to(device=memory.device, dtype=torch.bool)
        state_padding = torch.zeros(state_tokens.shape[:2], device=memory.device, dtype=torch.bool)
        memory_padding = torch.cat((prompt_padding, state_padding), dim=1)
        return memory, memory_padding

    def decode(
        self,
        shifted_actions: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> torch.Tensor:
        """Predict at each position from BOS and the preceding actions."""
        batch_size, length, _ = shifted_actions.shape
        self._check_horizon(length)

        previous_actions = shifted_actions[:, 1:].to(dtype=self.action_in.weight.dtype)
        action_tokens = self.action_in(previous_actions)
        bos = self.bos.to(dtype=memory.dtype).expand(batch_size, -1, -1)
        positions = self.positions[:, :length].to(dtype=memory.dtype)
        hidden = torch.cat((bos, action_tokens), dim=1) + positions
        memory_mask = ~memory_padding[:, None, None, :]

        for layer in self.layers:
            hidden = layer(hidden, memory, memory_mask)
        return self.action_out(hidden)

    def _check_horizon(self, length: int) -> None:
        if not 1 <= length <= self.positions.shape[1]:
            raise ValueError(f"Action sequence length {length} is outside the configured horizon")

    @torch.no_grad()
    def generate(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        actions: torch.Tensor,
        prefix_length: int = 0,
    ) -> torch.Tensor:
        """Keep each normalized RTC prefix and generate its suffix with cached attention."""
        batch_size, horizon, _ = actions.shape
        self._check_horizon(horizon)
        if not 0 <= prefix_length <= horizon:
            raise ValueError("RTC prefix length must be within the requested action horizon")
        if prefix_length == horizon:
            return actions.clone()

        memory_mask = ~memory_padding[:, None, None, :]
        memory_kv = [layer.project_memory(memory) for layer in self.layers]
        action_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.layers)
        positions = self.positions[:, :horizon].to(dtype=memory.dtype)
        bos = self.bos.to(dtype=memory.dtype).expand(batch_size, -1, -1)
        locked_actions = actions[:, :prefix_length].to(dtype=self.action_in.weight.dtype)
        action_tokens = torch.cat((bos, self.action_in(locked_actions)), dim=1)
        generated = torch.empty_like(actions)
        generated[:, :prefix_length] = actions[:, :prefix_length]
        for index in range(prefix_length, horizon):
            offset = 0 if index == prefix_length else index
            hidden = action_tokens + positions[:, offset : index + 1]
            for layer_index, layer in enumerate(self.layers):
                hidden, action_kv[layer_index] = layer.advance(
                    hidden, memory_kv[layer_index], memory_mask, action_kv[layer_index], offset, horizon
                )
            generated_action = self.action_out(hidden[:, -1]).to(dtype=actions.dtype)
            generated[:, index] = generated_action
            action_tokens = self.action_in(generated_action[:, None, :].to(dtype=self.action_in.weight.dtype))
        return generated

    def forward(
        self,
        shifted_actions: torch.Tensor,
        vlm_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        states: torch.Tensor,
    ) -> torch.Tensor:
        memory, memory_padding = self.encode_condition(vlm_hidden_states, attention_mask, states)
        return self.decode(shifted_actions, memory, memory_padding)
