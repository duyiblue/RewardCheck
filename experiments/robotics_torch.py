"""Audit a batched, synthetic joint controller with staggered timeouts and one policy update.

Run with --device cuda for mixed precision actor/critic inference and FP32 storage.
No simulator or trained weights required. All checks run after collecting the rollout.
"""

import argparse
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Normal

from rewardcheck import gae, rollout, sensitivity, terms

T, N, SAMPLE = 32, 2048, 16
GAMMA, LAM = 0.99, 0.95


@torch.no_grad()
def collect(net, device):
    slots = torch.arange(N, device=device)
    horizons = 12 + slots % 8
    age = torch.zeros_like(slots)
    state = torch.randn(N, 2, device=device) * 0.1
    actor, buffer, actions, ids = [], [], [], []
    parts, rewards, values, following, done = [], [], [], [], []
    for t in range(T):
        actor.append(state[:SAMPLE].clone())
        with torch.autocast(device, enabled=device == "cuda", dtype=torch.float16):
            output = net(state)
        if device == "cuda":
            assert output.dtype == torch.float16
        mean, value = output.float().unbind(-1)
        action = Normal(mean, 0.2).sample()
        torque = action.clamp(-1, 1)
        angle, velocity = state.unbind(-1)
        speed = 0.98 * velocity + 0.05 * (torque - angle.sin())
        final = torch.stack((angle + 0.05 * speed, speed), -1)
        age += 1
        timeout = age == horizons
        # The sparse term is paid for completing a fixed horizon.
        tracking = -final[:, 0].square()
        control = -0.01 * torque.square()
        bonus = timeout.float()
        parts.append(torch.stack((tracking, control, bonus), -1))
        rewards.append(tracking + control + bonus)
        values.append(value)
        with torch.autocast(device, enabled=device == "cuda", dtype=torch.float16):
            following.append(net(final)[:, 1].float())
        done.append(timeout)
        buffer.append(state.clone())
        actions.append(action)
        ids.append(t * N + slots)
        state = torch.where(timeout[:, None], torch.randn_like(state) * 0.1, final)
        age[timeout] = 0
    batch = {
        "values": torch.stack(values),
        "next_values": torch.stack(following),
        "terminated": torch.zeros(T, N, device=device, dtype=torch.bool),
        "truncated": torch.stack(done),
        "truncation": "bootstrap",
        "gamma": GAMMA,
        "gae_lambda": LAM,
    }
    names = ("tracking", "control", "completion")
    columns = dict(zip(names, torch.stack(parts).unbind(-1), strict=True))
    capture = tuple(torch.stack(x) for x in (actor, buffer, actions, ids))
    return columns, torch.stack(rewards), batch, capture


def advantages(reward, batch):
    # Full recomputation on device, including the final observation before each reset.
    residual = reward + GAMMA * batch["next_values"] - batch["values"]
    result = torch.empty_like(reward)
    carry = torch.zeros_like(reward[0])
    for t in reversed(range(T)):
        carry = residual[t] + GAMMA * LAM * carry * (~batch["truncated"][t])
        result[t] = carry
    return result


def check_rewards(columns, total, batch, adv):
    due = terms.Payment(batch["truncated"])
    report = terms.check_arrays(terms=columns, rewards=total, payments={"completion": due})
    assert report.ok, report
    effect = sensitivity.check_arrays(terms=columns, rewards=total, advantages=adv, **batch)
    assert effect.ok, effect
    errors = []
    for name, value in columns.items():
        expected = adv - advantages(total - value, batch)
        delta = torch.tensor(effect.metrics[name].delta, device=total.device)
        errors.append((expected - delta).abs().max().item())
    assert max(errors) < 1e-5, errors
    print(f"{report.metrics['completion'].paid} payments, max delta error {max(errors):.3g}")

    broken = total.clone()
    broken[17, 142] -= 1  # first timeout for this slot
    assert gae.check_arrays(rewards=broken, advantages=advantages(broken, batch), **batch).ok
    failed = terms.check_arrays(terms=columns, rewards=broken)
    assert [f.position for f in failed.findings if f.status == "FAIL"] == ["env=142 t=17"]
    sample = {k: v[:, :SAMPLE] for k, v in columns.items()}
    for dtype in (torch.float16, torch.bfloat16):
        cast = total[:, :SAMPLE].to(dtype)
        assert terms.check_arrays(terms=sample, rewards=cast).status == "UNKNOWN"
        cast[1, 2] = torch.nan
        assert terms.check_arrays(terms=sample, rewards=cast).status == "FAIL"


def update(net, capture, adv):
    actor, buffer, actions, ids = capture
    pick = torch.randperm(T * SAMPLE, device=ids.device)
    stored = buffer[:, :SAMPLE].reshape(-1, 2)[pick]
    keys = {"actor_ids": ids[:, :SAMPLE].flatten(), "stored_ids": ids[:, :SAMPLE].flatten()[pick]}
    paired = rollout.check_observations(actor.flatten(0, 1), stored, **keys)
    assert paired.ok, paired
    stored[0] = stored[1]
    assert rollout.check_observations(actor.flatten(0, 1), stored, **keys).status == "FAIL"
    windows = buffer[:, 0].clone().zero_()
    assert (
        rollout.check_observations(
            windows[:-1], windows[1:], actor_ids=range(T - 1), stored_ids=range(T - 1)
        ).status
        == "UNKNOWN"
    )

    # Train on shuffled actions, once each. Audit the IDs actually selected and the divisor.
    order = torch.randperm(N * T, device=ids.device)
    mean = net(buffer.flatten(0, 1)[order])[:, 0]
    logp = Normal(mean, 0.2).log_prob(actions.flatten()[order])
    divisor = logp.numel()
    loss = -(logp * adv.flatten()[order]).sum() / divisor
    uses = {
        "expected_ids": range(N * T),
        "consumed_ids": ids.flatten()[order],
        "expected_denominator": N * T,
    }
    assert rollout.check_loss("policy", **uses, denominator=divisor).ok
    assert rollout.check_loss("policy", **uses, denominator=divisor + 1).status == "FAIL"
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    before = net[0].weight.detach().clone()
    loss.backward()
    opt.step()
    assert torch.isfinite(net[0].weight).all() and not torch.equal(before, net[0].weight)


def run(device):
    torch.manual_seed(123)
    net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2)).to(device)
    columns, total, batch, capture = collect(net, device)
    adv = advantages(total, batch)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    check_rewards(columns, total, batch, adv)
    print(
        f"{N * T} actions on {device}, reward checks including fault probes {perf_counter() - start:.2f}s"
    )
    update(net, capture, adv)
    print("PASS shuffled observations, policy loss, fault probes and optimizer step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args().device)
