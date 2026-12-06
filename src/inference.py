from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import csv

from uncertainty import compute_token_metrics

from evaluation import (
    StopReason,
    build_math_prompt,
    evaluate_answer,
    extract_final_token_ids,
    get_stop_reason,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
SEED = 42
MAX_NEW_TOKENS = 1024

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "Qwen3-0.6B"

@dataclass
class GenerationResult:
    text: str
    token_ids: torch.Tensor
    logits: torch.Tensor
    final_text: str | None
    stop_reason: StopReason


def load_model(model_path: Path = MODEL_PATH):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model not found: {model_path}")

    device = torch.device("cuda")
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(f"Local model path: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
    use_fast=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
    ).to(device)

    model.eval()

    return model, tokenizer



@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> GenerationResult:

    print(
    f"Generation budget: {max_new_tokens} tokens",
    flush=True,
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        return_dict_in_generate=True,
        output_logits=True,
        use_cache=True,
    )

    input_length = inputs.input_ids.shape[1]

    token_ids = outputs.sequences[0, input_length:].cpu()

    logits = torch.stack([
        step_logits[0].float().cpu()
        for step_logits in outputs.logits
    ])

    assert logits.shape[0] == token_ids.numel()

    generated_text = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
    )

    generated_ids = token_ids.tolist()

    stop_reason = get_stop_reason(
        generated_ids,
        model.generation_config.eos_token_id,
        max_new_tokens,
    )

    end_think_id = tokenizer.convert_tokens_to_ids("</think>")

    final_ids = extract_final_token_ids(
        generated_ids,
        end_think_id,
    )

    final_text = (
        tokenizer.decode(
            final_ids,
            skip_special_tokens=True,
        ).strip()
        if final_ids is not None
        else None
    )

    return GenerationResult(
        text=generated_text,
        token_ids=token_ids,
        logits=logits,
        final_text=final_text,
        stop_reason=stop_reason,
    )



def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()

    return -(probs * log_probs).sum(dim=-1)


def plot_entropy(entropy: torch.Tensor) -> None:
    output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.plot(
        range(1, len(entropy) + 1),
        entropy.numpy(),
        linewidth=1.2,
    )

    plt.xlabel("Token position")
    plt.ylabel("Entropy (nats)")
    plt.title("Token-level entropy during LLM generation")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "entropy_trajectory.png",
        dpi=200,
    )

    plt.show()

def save_token_metrics(
    result: GenerationResult,
    metrics: dict[str, torch.Tensor],
    tokenizer,
) -> None:

    output_dir = PROJECT_ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "token_metrics.csv"

    tokens = tokenizer.convert_ids_to_tokens(
        result.token_ids.tolist()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "position",
                "token_id",
                "token",
                *metrics.keys(),
            ],
        )

        writer.writeheader()

        for i, token in enumerate(tokens):
            writer.writerow(
                {
                    "position": i + 1,
                    "token_id": result.token_ids[i].item(),
                    "token": token,
                    **{
                        name: values[i].item()
                        for name, values in metrics.items()
                    },
                }
            )

    print(f"\nToken metrics saved to: {output_path}")


def main() -> None:
    torch.manual_seed(SEED)

    print(f"Loading model: {MODEL_NAME}")

    model, tokenizer = load_model()

    question = (
    "A store reduces a $120 item by 20%, "
    "then adds 10% sales tax. "
    "What is the final price?"
    )

    reference_answer = "105.6"

    prompt = build_math_prompt(question)

    result = generate(model, tokenizer, prompt)

    evaluation = evaluate_answer(
    result.final_text,
    reference_answer,
    result.stop_reason,
    )

    metrics = compute_token_metrics(
    result.logits,
    result.token_ids,
    )

    entropy = metrics["entropy"]

    print(f"\nPrompt:\n{prompt}")
    print(f"\nGenerated text:\n{result.text}")
    print(f"\nFinal response: {result.final_text}")
    print(f"Reference answer: {reference_answer}")
    print(f"Predicted answer: {evaluation.predicted_answer}")
    print(f"Stop reason: {result.stop_reason}")
    print(f"Evaluation status: {evaluation.status}")
    print(f"Correct: {evaluation.is_correct}")

    print(f"\nDevice: {model.device}")
    print(f"Model dtype: {model.dtype}")
    print(f"Generated tokens: {len(result.token_ids)}")
    print(f"Logits shape: {result.logits.shape}")
    print(f"Mean entropy: {entropy.mean().item():.4f}")
    print(f"Maximum entropy: {entropy.max().item():.4f}")
    print(
        f"Peak allocated VRAM: "
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
    )
    
    if result.stop_reason == "length":
        print("Warning: generation token budget reached.")

    save_token_metrics(result, metrics, tokenizer)
    plot_entropy(entropy)


if __name__ == "__main__":
    main()
