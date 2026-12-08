import math
from types import SimpleNamespace

import pytest
import torch

from src.adaptive_inference import EntropyController, EntropyPolicy, generate_tokens


def test_frozen_policy():
    policy = EntropyPolicy()
    assert (policy.prefix, policy.low_budget, policy.high_budget) == (256, 1024, 2048)
    assert policy.should_continue(policy.threshold)
    assert not policy.should_continue(policy.threshold + 0.001)
    with pytest.raises(ValueError):
        policy.should_continue(float("nan"))


@pytest.mark.parametrize("logits, expected, stop", [
    ([0.0, 0.0], math.log(2), True),
    ([0.0, -1000.0], 0.0, False),
])
def test_controller(logits, expected, stop):
    policy = EntropyPolicy(prefix=2, low_budget=4, high_budget=8)
    controller = EntropyController(policy, prompt_length=3)
    output = SimpleNamespace(logits=torch.tensor([[logits]]))
    for step in range(1, 5):
        controller.capture(None, (), output)
        decision = controller(torch.zeros((1, 3 + step), dtype=torch.long), None)
        assert decision.shape == (1,)
        assert decision.item() == (stop and step == 4)
    assert controller.mean_entropy == pytest.approx(expected)
    assert len(controller.entropies) == 2


def test_generation_with_tiny_qwen3():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=64,
        eos_token_id=None, pad_token_id=0,
    )
    torch.manual_seed(7)
    model = transformers.Qwen3ForCausalLM(config).eval()
    inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)}

    torch.manual_seed(42)
    baseline = generate_tokens(model, inputs, "fixed2048", EntropyPolicy(2, 4, 8, 0.0))
    torch.manual_seed(42)
    stopped = generate_tokens(model, inputs, "adaptive", EntropyPolicy(2, 4, 8, 0.0))
    torch.manual_seed(42)
    continued = generate_tokens(model, inputs, "adaptive", EntropyPolicy(2, 4, 8, 10.0))

    assert len(baseline.token_ids) == 8
    assert len(stopped.token_ids) == 4
    assert stopped.policy_stop_requested
    assert stopped.token_ids == baseline.token_ids[:4]
    assert continued.token_ids == baseline.token_ids
    assert not continued.policy_stop_requested
    assert stopped.mean_entropy == pytest.approx(continued.mean_entropy)
    assert not model._forward_hooks
