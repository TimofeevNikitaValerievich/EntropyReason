"""Online implementation of the frozen EntropyReason continuation policy."""

import argparse
import math
import time
from dataclasses import dataclass
from typing import Literal

import torch


Mode = Literal["adaptive", "fixed1024", "fixed2048"]
DEMO_QUESTION = (
    "A store reduces a $120 item by 20%, "
    "then adds 10% sales tax. What is the final price?"
)


@dataclass(frozen=True)
class EntropyPolicy:
    prefix: int = 256
    low_budget: int = 1024
    high_budget: int = 2048
    threshold: float = 0.4096155603545459

    def __post_init__(self) -> None:
        if not 0 < self.prefix <= self.low_budget < self.high_budget:
            raise ValueError("Expected 0 < prefix <= low_budget < high_budget.")
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Expected a finite nonnegative threshold.")

    def should_continue(self, mean_entropy: float) -> bool:
        if not math.isfinite(mean_entropy):
            raise ValueError("Non-finite mean entropy.")
        return mean_entropy <= self.threshold


class EntropyController:
    """Observe raw next-token logits and stop at the low budget if needed."""

    def __init__(self, policy: EntropyPolicy, prompt_length: int):
        self.policy = policy
        self.prompt_length = prompt_length
        self.entropies: list[torch.Tensor] = []
        self.mean_entropy: float | None = None
        self.requested_stop = False

    def capture(self, module, args, output) -> None:
        if len(self.entropies) >= self.policy.prefix:
            return

        logits = output.logits[:, -1, :].float()
        if logits.shape[0] != 1:
            raise ValueError("EntropyReason supports a single sequence.")

        probs = torch.log_softmax(logits, dim=-1).exp()
        entropy = -torch.special.xlogy(probs, probs).sum()
        self.entropies.append(entropy.detach())

        if len(self.entropies) == self.policy.prefix:
            self.mean_entropy = (
                torch.stack(self.entropies).cpu().double().mean().item()
            )

    def __call__(self, input_ids, scores, **kwargs) -> torch.Tensor:
        generated = input_ids.shape[1] - self.prompt_length

        if generated == self.policy.low_budget:
            if self.mean_entropy is None:
                raise RuntimeError("The complete entropy prefix was not captured.")

            self.requested_stop = not self.policy.should_continue(
                self.mean_entropy
            )

        return torch.full(
            (input_ids.shape[0],),
            self.requested_stop,
            dtype=torch.bool,
            device=input_ids.device,
        )


@dataclass(frozen=True)
class TokenGeneration:
    token_ids: list[int]
    mean_entropy: float | None
    policy_stop_requested: bool


@torch.inference_mode()
def generate_tokens(
    model,
    inputs,
    mode: Mode = "adaptive",
    policy: EntropyPolicy = EntropyPolicy(),
) -> TokenGeneration:
    if mode not in ("adaptive", "fixed1024", "fixed2048"):
        raise ValueError(f"Unknown mode: {mode}")

    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("EntropyReason supports a single sequence.")

    prompt_length = inputs["input_ids"].shape[1]
    budget = policy.low_budget if mode == "fixed1024" else policy.high_budget

    controller = None
    handle = None
    extra = {}

    if mode == "adaptive":
        from transformers import StoppingCriteriaList

        controller = EntropyController(policy, prompt_length)
        handle = model.register_forward_hook(controller.capture)
        extra["stopping_criteria"] = StoppingCriteriaList([controller])

    try:
        outputs = model.generate(
            **inputs,
            max_new_tokens=budget,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            num_beams=1,
            num_return_sequences=1,
            use_cache=True,
            disable_compile=True,
            return_dict_in_generate=True,
            output_logits=False,
            output_scores=False,
            **extra,
        )
    finally:
        if handle is not None:
            handle.remove()

    token_ids = outputs.sequences[0, prompt_length:].cpu().tolist()

    if controller is not None:
        expected = min(len(token_ids), policy.prefix)
        if len(controller.entropies) != expected:
            raise RuntimeError("Raw logits and generated tokens are misaligned.")

    return TokenGeneration(
        token_ids=token_ids,
        mean_entropy=controller.mean_entropy if controller else None,
        policy_stop_requested=controller.requested_stop if controller else False,
    )


@dataclass(frozen=True)
class AdaptiveResult:
    token_ids: list[int]
    text: str
    final_text: str | None
    mean_entropy: float | None
    stop_reason: str
    generation_seconds: float
    peak_vram_gib: float | None

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)


def run_inference(
    model,
    tokenizer,
    question: str,
    *,
    mode: Mode = "adaptive",
    seed: int = 42,
    policy: EntropyPolicy = EntropyPolicy(),
) -> AdaptiveResult:
    if __package__:
        from .evaluation import build_math_prompt, extract_final_token_ids, get_stop_reason
    else:
        from evaluation import build_math_prompt, extract_final_token_ids, get_stop_reason

    messages = [{"role": "user", "content": build_math_prompt(question)}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)

    torch.manual_seed(seed)
    cuda = model.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)

    start = time.perf_counter()
    generated = generate_tokens(model, inputs, mode, policy)
    if cuda:
        torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(model.device) / 1024**3 if cuda else None

    ids = generated.token_ids
    budget = policy.low_budget if mode == "fixed1024" else policy.high_budget
    reason = get_stop_reason(ids, model.generation_config.eos_token_id, budget)
    # Natural EOS takes precedence even if it occurs at the decision boundary.
    if reason != "eos" and generated.policy_stop_requested:
        reason = "policy"

    final_ids = extract_final_token_ids(ids, tokenizer.convert_tokens_to_ids("</think>"))
    final_text = (
        tokenizer.decode(final_ids, skip_special_tokens=True).strip()
        if final_ids is not None else None
    )

    return AdaptiveResult(
        token_ids=ids,
        text=tokenizer.decode(ids, skip_special_tokens=True),
        final_text=final_text,
        mean_entropy=generated.mean_entropy,
        stop_reason=reason,
        generation_seconds=elapsed,
        peak_vram_gib=peak,
    )


def main() -> None:
    from inference import load_model
    from evaluation import evaluate_answer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEMO_QUESTION)
    parser.add_argument("--reference-answer", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("adaptive", "fixed1024", "fixed2048", "compare"), default="adaptive")
    args = parser.parse_args()

    reference = args.reference_answer
    if reference is None and args.question == DEMO_QUESTION:
        reference = "105.6"

    model, tokenizer = load_model()
    modes = ("fixed1024", "fixed2048", "adaptive") if args.mode == "compare" else (args.mode,)
    results = {}

    print(f"\nQuestion: {args.question}\n")
    for mode in modes:
        result = run_inference(model, tokenizer, args.question, mode=mode, seed=args.seed)
        results[mode] = result
        print(f"\nMode: {mode}")
        print(f"Generated tokens: {result.generated_tokens}")
        if result.mean_entropy is not None:
            print(f"Mean entropy (first 256 tokens): {result.mean_entropy:.8f}")
        print(f"Stop reason: {result.stop_reason}")
        print(f"Generation time: {result.generation_seconds:.2f} s")
        if result.peak_vram_gib is not None:
            print(f"Peak allocated VRAM: {result.peak_vram_gib:.2f} GiB")
        print(f"Final response: {result.final_text}")

        if reference is not None:
            evaluation = evaluate_answer(
                result.final_text, reference,
                "other" if result.stop_reason == "policy" else result.stop_reason,
            )
            print(f"Evaluation status: {evaluation.status}")

        if result.stop_reason != "eos":
            print("Warning: generation did not finish normally.")

    if args.mode == "compare":
        baseline = results["fixed2048"].token_ids
        for mode in ("fixed1024", "adaptive"):
            ids = results[mode].token_ids
            print(f"{mode} matches fixed2048 prefix: {ids == baseline[:len(ids)]}")
        print("Timing is a single-run observation, not a latency benchmark.")


if __name__ == "__main__":
    main()
