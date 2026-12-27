"""vLLM #33013 (b): the recording hook is never installed, so every returned expert id is 0.

FusedMoE.__init__ asks for the capturer, which does not exist yet at that point: the server
creates it later, in initialize_kv_cache. No error is raised and the zero-filled buffer is
returned. Upstream code executed (before 15f40b20, after 13b842f2): the statement of
FusedMoE.__init__ that installs the hook (before) or GPUModelRunner.
_bind_routed_experts_capturer (after), FusedMoE.forward_impl, FusedTopKRouter, BaseRouter
and RoutedExpertsCapturer. Harness: _vmoe.py, which keeps upstream's start-up order, and a
trainer that replays the returned expert ids. Load balancing is off.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import _lib as L
import _vmoe

SHAS = {"before": "15f40b20aadf27af43bdae38bf4644b82e21634f", "after": "13b842f2714558abd96f260ab450d192ce687ffb"}

if __name__ == "__main__":
    _vmoe.run(
        L.outdir_from_argv(), "e22", SHAS, seed=22, lengths=(14, 19, 11, 16), start=(0, 1, 1, 4), eplb=False, rebalance_at=None,
        notes="Engine: vLLM, MoE model, routed experts returned. The trainer replays them: "
              "routes[i][t][layer] = expert ids for token t of prompt+response (none for the last token).")
