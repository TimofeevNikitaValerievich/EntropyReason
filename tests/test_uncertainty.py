import math

import torch

from src.uncertainty import compute_token_metrics


def test_uniform_distribution():
    logits = torch.zeros(1, 4)
    token_ids = torch.tensor([2])

    metrics = compute_token_metrics(logits, token_ids)

    expected = {
        "entropy": math.log(4),
        "normalized_entropy": 1.0,
        "nll": math.log(4),
        "max_probability": 0.25,
        "probability_margin": 0.0,
    }

    for name, value in expected.items():
        torch.testing.assert_close(
            metrics[name],
            torch.tensor([value]),
        )


def test_confident_distribution():
    logits = torch.tensor([[0.0, -1000.0]])
    token_ids = torch.tensor([0])

    metrics = compute_token_metrics(logits, token_ids)

    torch.testing.assert_close(
        metrics["entropy"],
        torch.tensor([0.0]),
    )

    torch.testing.assert_close(
        metrics["max_probability"],
        torch.tensor([1.0]),
    )

    torch.testing.assert_close(
        metrics["probability_margin"],
        torch.tensor([1.0]),
    )


def test_nll_uses_generated_token():
    logits = torch.tensor([[0.8, 0.2]]).log()
    token_ids = torch.tensor([1])

    metrics = compute_token_metrics(logits, token_ids)

    torch.testing.assert_close(
        metrics["nll"],
        torch.tensor([-math.log(0.2)]),
    )

    torch.testing.assert_close(
        metrics["probability_margin"],
        torch.tensor([0.6]),
    )


def test_chunking():
    logits = torch.arange(
        20, dtype=torch.float32
    ).reshape(5, 4)

    token_ids = torch.tensor([0, 1, 2, 3, 0])

    full = compute_token_metrics(logits, token_ids)

    chunked = compute_token_metrics(
        logits,
        token_ids,
        chunk_size=2,
    )

    for name in full:
        torch.testing.assert_close(
            full[name],
            chunked[name],
        )
