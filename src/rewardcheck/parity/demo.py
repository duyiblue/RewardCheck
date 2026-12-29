"""Replay one response from paired vLLM runs. See docs/validation/parity.md for provenance."""

import json
import math
from importlib.resources import files

from .capture import Evidence, from_arrays
from .compare import Gate, check


def demo() -> int:
    """Reproduce a missing temperature setting without a model or trainer."""
    data = json.loads(files("rewardcheck.parity").joinpath("qwen.json").read_text(encoding="utf-8"))
    raw, actor, drawn = data["rollout"], data["actor"], data["processed"]
    revision = data["revision"]
    # Deliberately reproduce the logging mistake. The actual temperature was 0.7.
    evidence = Evidence(
        rollout_revision=revision,
        actor_revision=revision,
        source="frozen_recompute",
        inputs_matched=True,
        raw_t1_unfiltered=True,
    )
    limits = Gate(0.15, 0.05, min_tokens=96, min_prompts=1)
    print(f"Qwen3-0.6B | one response, {len(raw)} tokens | offline replay")
    print(f"Logged temperature 1. Actual sampling temperature {data['temperature']}.")
    for label, processed in (("Raw scores only", None), ("Add sampling scores", [drawn])):
        case = from_arrays(rollout=[raw], actor=[actor], processed=processed, evidence=evidence)
        result = check(case, gate=limits)
        print(f"\n{label}   {result.status}")
        print("  " + " ".join(f"{k}={v}" for k, v in result.coverage.items()))
        if processed is None and not result.ok:
            raise RuntimeError("expected agreement on raw scores")
    if result.sampling != "FAIL":
        raise RuntimeError("expected a sampling discrepancy")

    t = max(range(len(raw)), key=lambda i: abs(raw[i] - drawn[i]))
    print(f"\nLargest sampling gap at response_token={t} (zero-based)")
    for name, value in (("Engine", raw[t]), ("Frozen trainer", actor[t]), ("Sampling", drawn[t])):
        print(f"  {name:<15} {math.exp(value):.5%}")
    print(f"\nNext step for this case: {result.next_probe}")
    return 0
