"""vLLM #33013 (a): with expert load balancing, physical slots are returned as expert ids.

"before" is 2f03035a and not the parent of the fix: from 327a02d8 (#30623) up to the fix a
second fault, shown in e22, kept the recording code from running at all and hid this one.
Upstream code executed. Before: FusedMoE._select_experts and set_eplb_state, fused_topk,
eplb_map_to_physical_and_record. After (13b842f2): FusedMoE.forward_impl, FusedTopKRouter,
BaseRouter and GPUModelRunner._bind_routed_experts_capturer. Both: the EPLB state and
DefaultEplbPolicy.rebalance_experts, RoutedExpertsCapturer. Harness: _vmoe.py, one rebalance
during the rollout, and a trainer that replays the returned expert ids.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TORCHDYNAMO_DISABLE"] = "1"  # torch.compile only wraps the mapping function
import _lib as L
import _vmoe

SHAS = {"before": "2f03035a618f03c412b8a540606c7b1816839390", "after": "13b842f2714558abd96f260ab450d192ce687ffb"}

if __name__ == "__main__":
    _vmoe.run(
        L.outdir_from_argv(), "e18", SHAS, seed=18, lengths=(8, 21, 17, 15), start=(0, 0, 2, 11), eplb=True, rebalance_at=9,
        notes="Engine: vLLM, expert parallel with load balancing on, routed experts returned. The trainer replays them: "
              "routes[i][t][layer] = expert ids for token t of prompt+response (none for the last token).")
