"""Harness for slime's examples/retool/generate_with_retool.py (cases f13 and f14). No upstream code in this file."""
import asyncio
from argparse import Namespace

from _common import *

FILE = "examples/retool/generate_with_retool.py"
WORDS = ["Find the sum of the first ten primes.", "How many digits does 2**40 have?", "Simplify (a+b)**2 - a**2.",
         "What is 17 * 23?", "Give the area of a circle of radius 3.", "Is 221 a prime number?"]


def policy(sha, seed):
    """A tokenizer and a tiny Qwen2, both trained on the text of the example itself."""
    text = read("slime", sha, FILE)
    tok = tiny_bpe(text, 420)
    return tok, fit(tiny_hf(seed=seed, vocab=len(tok)), tok(text)["input_ids"], 150, seed)


def example(sha, tok):
    """The upstream example as a module. The sandbox is a stand-in: nothing the model writes is executed."""
    drop_modules("slime")

    class Tools:
        def get_tool_specs(self):
            return []

        async def execute_tool(self, name, arguments):
            return "ok"

    stub("tool_sandbox", SEMAPHORE=asyncio.Semaphore(8), TOOL_CONFIGS={"max_turns": 16, "max_tool_calls": 16},
         tool_registry=Tools())
    stub("slime.rollout.sglang_rollout", GenerateState=lambda args: Namespace(tokenizer=tok))
    stub("slime.rollout.rm_hub.math_dapo_utils", compute_score=None)
    stub("slime.utils.http_utils", post=None)
    module_from("slime", sha, "slime/utils/types.py", "slime.utils.types")
    return module_from("slime", sha, FILE, "generate_with_retool")


ARGS = Namespace(partial_rollout=False, sglang_router_ip="127.0.0.1", sglang_router_port=0,
                 rollout_max_context_len=1000)
