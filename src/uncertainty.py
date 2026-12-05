import math

import torch


@torch.inference_mode()
def compute_token_metrics(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    chunk_size: int = 64,
) -> dict[str, torch.Tensor]:

    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError(
            "Expected non-empty logits with shape (T, V), V >= 2."
        )

    if token_ids.shape != (logits.shape[0],):
        raise ValueError(
            "Expected one generated token ID per row."
        )

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    names = (
        "entropy",
        "normalized_entropy",
        "nll",
        "max_probability",
        "probability_margin",
    )

    chunks = []
    max_entropy = math.log(logits.shape[1])

    token_ids = token_ids.to(
        logits.device,
        dtype=torch.long,
    )

    for start in range(0, logits.shape[0], chunk_size):
        end = start + chunk_size

        log_probs = torch.log_softmax(
            logits[start:end].float(),
            dim=-1,
        )
        probs = log_probs.exp()

        entropy = -torch.special.xlogy(
            probs, probs
        ).sum(dim=-1)

        nll = -log_probs.gather(
            1, token_ids[start:end, None]
        ).squeeze(1)

        top_two = probs.topk(2, dim=-1).values

        chunks.append(
            torch.stack(
                (
                    entropy,
                    entropy / max_entropy,
                    nll,
                    top_two[:, 0],
                    top_two[:, 0] - top_two[:, 1],
                ),
                dim=1,
            )
        )

    values = torch.cat(chunks, dim=0)

    return {
        name: values[:, i]
        for i, name in enumerate(names)
    }
