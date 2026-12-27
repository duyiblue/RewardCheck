"""Mixture-of-experts helpers for the routing cases. Nothing here is upstream code.

The trainer replays the expert ids that the engine returned (router replay): it keeps
its own router weights and only takes the choice of experts from the recorded rows.
rows[t][layer] = expert ids for token t of prompt+response. The last token has no row
and needs none, because nothing after it is scored.
"""
from __future__ import annotations

import contextlib


def blocks(model):
    return [layer.mlp for layer in model.model.layers]


def router_logits(block, hidden):
    import torch.nn.functional as F

    return F.linear(hidden, block.gate.weight)


@contextlib.contextmanager
def replay(model, rows):
    import torch

    table = torch.as_tensor(rows).long()

    def forced(gate, layer):
        def forward(hidden_states):
            logits = torch.nn.functional.linear(hidden_states.reshape(-1, gate.hidden_dim), gate.weight)
            picked = torch.softmax(logits, dim=-1, dtype=torch.float).gather(-1, table[:, layer])
            if gate.norm_topk_prob:
                picked = picked / picked.sum(dim=-1, keepdim=True)
            return logits, picked.to(logits.dtype), table[:, layer]

        return forward

    gates = [b.gate for b in blocks(model)]
    for i, gate in enumerate(gates):
        gate.forward = forced(gate, i)
    try:
        yield
    finally:
        for gate in gates:
            del gate.forward


def replayed_logprobs(model, prompt, response, rows):
    """C under router replay: one full forward pass that uses the recorded experts."""
    import torch

    ids, p = list(prompt) + list(response), len(prompt)
    assert len(rows) == len(ids) - 1, (len(rows), len(ids))
    with replay(model, rows):
        logits = model(input_ids=torch.tensor([ids[:-1]]), use_cache=False).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return [float(lp[p - 1 + t, tok]) for t, tok in enumerate(response)]


def changed(keys, got, want, eps=1e-4):
    """Response tokens whose score moved because other experts were replayed."""
    return [[k, t] for k, a, b in zip(keys, got, want) for t, (x, y) in enumerate(zip(a, b)) if abs(x - y) > eps]
