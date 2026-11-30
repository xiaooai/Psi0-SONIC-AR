import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from psi.config.model_psi0 import Psi0ModelConfig
from psi.models.psi0 import Psi0Model


def make_policy(mode):
    qwen = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            vision_config={
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "patch_size": 2,
                "num_position_embeddings": 16,
                "out_hidden_size": 32,
                "deepstack_visual_indexes": [0, 1],
            },
            image_token_id=60,
            video_token_id=61,
            vision_start_token_id=62,
            vision_end_token_id=63,
            attn_implementation="sdpa",
        )
    )
    return Psi0Model(
        Psi0ModelConfig(
            action_generation=mode,
            action_chunk_size=6,
            action_dim=78,
            odim=43,
            ar_decoder_hidden_dim=32,
            ar_decoder_num_layers=2,
            ar_decoder_num_heads=4,
            dropout=0,
        ),
        qwen,
    )


def multimodal_inputs():
    return dict(
        input_ids=torch.tensor([[9, 62, 60, 60, 63, 7, 0], [8, 62, 60, 60, 63, 10, 11]]),
        attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]]),
        image_grid_thw=torch.tensor([[1, 2, 4], [1, 2, 4]]),
        pixel_values=torch.randn(16, 24),
        states=torch.randn(2, 1, 43),
    )


@pytest.mark.parametrize("mode", ["qwen_ar", "decoder_ar"])
def test_sonic_ar_is_causal_and_rollout_preserves_rtc_prefix(mode):
    torch.manual_seed(0)
    policy = make_policy(mode).eval()
    inputs = multimodal_inputs()
    actions = torch.randn(2, 6, 78)

    with torch.no_grad():
        expected = policy(**inputs, action_samples=actions).action
        collated = dict(inputs, pixel_values=inputs["pixel_values"].reshape(2, 8, 24))
        torch.testing.assert_close(policy(**collated, action_samples=actions).action, expected)
        changed = actions.clone()
        changed[:, 3:] += 10
        torch.testing.assert_close(policy(**inputs, action_samples=changed).action[:, :4], expected[:, :4])

        for delay in (0, 3):
            rollout = policy.generate_actions_from_inputs(**inputs, prev_actions=actions, inference_delay=delay)
            assert rollout.shape == actions.shape
            assert torch.equal(rollout[:, :delay], actions[:, :delay])
            teacher_forced = policy(**inputs, action_samples=rollout).action
            torch.testing.assert_close(rollout[:, delay:], teacher_forced[:, delay:], atol=1e-5, rtol=1e-4)


def test_qwen_ar_backpropagates_through_language_and_vision_layers():
    policy = make_policy("qwen_ar").train()
    actions = torch.randn(2, 6, 78)
    loss = (policy(**multimodal_inputs(), action_samples=actions).action - actions).square().mean()
    loss.backward()

    assert policy.vlm_model.model.language_model.layers[0].self_attn.q_proj.weight.grad is not None
    assert policy.vlm_model.model.visual.patch_embed.proj.weight.grad is not None
    assert policy.action_header.action_out.weight.grad is not None
