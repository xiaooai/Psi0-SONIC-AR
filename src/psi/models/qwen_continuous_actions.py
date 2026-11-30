import torch
from torch import nn
from torch.nn import functional as F


class QwenContinuousActionIO(nn.Module):
    """Project continuous inputs into Qwen and read actions from its hidden states."""

    def __init__(self, action_dim: int, state_dim: int, hidden_dim: int):
        super().__init__()
        self.state_in = nn.Linear(state_dim, hidden_dim)
        self.action_in = nn.Linear(action_dim, hidden_dim)
        self.action_out = nn.Linear(hidden_dim, action_dim)
        self.start = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def _prefill(
        self, vlm, input_ids, attention_mask, pixel_values, image_grid_thw, states, past_actions, *, use_cache
    ):
        backbone = vlm.model
        prompt = vlm.get_input_embeddings()(input_ids)
        state_tokens = self.state_in(states.to(self.state_in.weight.dtype))
        action_tokens = self.action_in(past_actions.to(self.action_in.weight.dtype))
        suffix = torch.cat((state_tokens, self.start.expand(prompt.shape[0], -1, -1), action_tokens), dim=1)
        inputs_embeds = torch.cat((prompt, suffix.to(prompt.dtype)), dim=1)

        # Compute image rotary positions from token IDs before appending continuous embeddings.
        prompt_positions, _ = backbone.get_rope_index(
            input_ids=input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
        )
        last_prompt_position = prompt_positions.masked_fill(~attention_mask.bool()[None], -1).amax(dim=(0, 2))
        suffix_positions = last_prompt_position[:, None] + torch.arange(
            1, suffix.shape[1] + 1, device=prompt.device
        )
        position_ids = torch.cat((prompt_positions, suffix_positions[None].expand(3, -1, -1)), dim=-1)
        attention_mask = F.pad(attention_mask, (0, suffix.shape[1]), value=1)
        output = backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=use_cache,
        )
        return output, attention_mask, position_ids[..., -1:]

    def forward(self, vlm, input_ids, attention_mask, pixel_values, image_grid_thw, states, actions):
        output, _, _ = self._prefill(
            vlm, input_ids, attention_mask, pixel_values, image_grid_thw, states, actions[:, :-1], use_cache=False
        )
        action_hidden = output.last_hidden_state[:, -actions.shape[1] :]
        return self.action_out(action_hidden.to(self.action_out.weight.dtype))

    def generate(self, vlm, input_ids, attention_mask, pixel_values, image_grid_thw, states, actions, prefix_length):
        output, prefill_mask, last_position = self._prefill(
            vlm, input_ids, attention_mask, pixel_values, image_grid_thw, states,
            actions[:, :prefix_length], use_cache=True,
        )
        prefill_length = prefill_mask.shape[1]
        mask = F.pad(prefill_mask, (0, actions.shape[1] - prefix_length - 1), value=1)
        embedding_dtype = vlm.get_input_embeddings().weight.dtype
        for index in range(prefix_length, actions.shape[1]):
            hidden = output.last_hidden_state[:, -1:]
            next_action = self.action_out(hidden.to(self.action_out.weight.dtype))
            actions[:, index : index + 1] = next_action
            if index + 1 < actions.shape[1]:
                offset = index + 1 - prefix_length
                output = vlm.model(
                    inputs_embeds=self.action_in(next_action.to(self.action_in.weight.dtype)).to(embedding_dtype),
                    attention_mask=mask[:, : prefill_length + offset],
                    position_ids=last_position + offset,
                    past_key_values=output.past_key_values,
                    use_cache=True,
                )
        return actions
