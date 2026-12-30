"""Observe the first real rollout of RSL-RL 6.1.0's single-process PPO."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from importlib.metadata import version
from typing import Any

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel

from . import gae, terms
from ._live import LiveCheck, RolloutReport
from .report import Finding, Report


def _shape_error(name: str, actual: Any, expected: Any, position: str = "") -> Finding:
    check = {"rewards": "reward_sum", "returns": "gae_input"}.get(name, name)
    if name.startswith("obs:"):
        check = "observations"
    reason = f"{name} expected tensor shape {expected}, got {actual}"
    return Finding("FAIL", check, position, reason=reason)


def _compare(name: str, entry: Any, stored: Any, field: str = "") -> Finding:
    """RolloutStorage preserves the time and environment axes until update()."""
    if entry.shape != stored.shape:
        return Finding("UNKNOWN", name, reason="unexpected storage shape")
    mismatch = (entry != stored) | ~torch.isfinite(entry)
    bad = mismatch.reshape(*entry.shape[:2], -1).any(-1).nonzero()
    if len(bad):
        t, e = bad[0].tolist()
        where = f"env={e} t={t}" + (f" field={field}" if field else "")
        return Finding("FAIL", name, where, reason="PPO input or storage is nonfinite or changed")
    return Finding("PASS", name)


class CheckedPPO(PPO):  # type: ignore[misc]
    """Set algorithm.class_name to 'rewardcheck.rsl_rl:CheckedPPO'.

    Observe up to 16 complete environments. Set algorithm.rewardcheck_strict
    to True to block the first update unless all observed checks pass.
    Set algorithm.rewardcheck_require to a list of mandatory coverage names.
    """

    def __init__(
        self,
        *args: Any,
        rewardcheck_strict: bool = False,
        rewardcheck_require: Collection[str] = (),
        **kwargs: Any,
    ) -> None:
        if version("rsl-rl-lib") != "6.1.0":
            raise ValueError("CheckedPPO requires rsl-rl-lib 6.1.0")
        self._check = LiveCheck("RSL-RL", strict=rewardcheck_strict, require=rewardcheck_require)
        super().__init__(*args, **kwargs)
        if (
            self.is_multi_gpu
            or self.rnd
            or self.symmetry
            or self.actor.is_recurrent
            or self.critic.is_recurrent
        ):
            raise ValueError(
                "CheckedPPO requires single-process feedforward PPO without RND or symmetry"
            )
        st = self.storage
        self._envs = min(16, st.num_envs)
        self._settings = (id(st), st.num_transitions_per_env, st.num_envs, self.gamma, self.lam)
        self._rows: dict[str, list[Any]] = defaultdict(list)
        # Avoid retaining images or unbounded custom inputs during a long rollout.
        self._fields = (
            tuple(dict.fromkeys(self.actor.obs_groups)) if type(self.actor) is MLPModel else ()
        )
        fields = [st.observations[key][:, : self._envs] for key in self._fields]
        if any(v.ndim != 3 for v in fields) or sum(v.nbytes for v in fields) > 16 * 2**20:
            self._fields = ()
        # VecEnv.step returns a vector per field. Check all environments before
        # slicing so a singleton timeout cannot broadcast into a second reward.
        size = st.num_envs
        self._shapes = {
            "rewards": (size,),
            "dones": (size,),
            "time_outs": (size,),
            "actions_log_prob": (size,),
            "actions": (size, *st.actions_shape),
            "values": (size, 1),
            "bootstrap": (size, 1),
            "advantages": (st.num_transitions_per_env, size, 1),
            **{f"obs:{key}": tuple(st.observations[key].shape[1:]) for key in self._fields},
        }

    @property
    def report(self) -> RolloutReport | None:
        """The first rollout's result, or None until the check runs."""
        return self._check.report

    def compile(self, mode: str | None = None) -> None:
        if mode is not None:
            raise ValueError("CheckedPPO requires uncompiled actor and critic")
        super().compile(mode)

    def _freeze(self, name: str, value: Any, *, time_major: bool = False) -> None:
        if not self._check.pending:
            return
        try:
            expected = self._shapes[name]
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else None
            if shape == expected:
                sample = value[:, : self._envs] if time_major else value[: self._envs]
                self._rows[name].append(sample.detach().clone())
                return
        except Exception as exc:  # noqa: BLE001 - isolate snapshot errors from training
            self._rows.clear()
            self._check.error(exc)
            return
        self._rows.clear()
        issue = _shape_error(name, shape, expected, f"t={self.storage.step}")
        self._check.run(lambda: Report((issue,), "6.1.0 PPO rollout=1 before update"))

    def act(self, obs: Any) -> Any:
        actions = super().act(obs)
        if self._check.pending:
            # env.step() can overwrite the frame before PPO writes the transition.
            for key in self._fields:
                self._freeze(f"obs:{key}", obs.get(key))
            self._freeze("actions", actions)
            self._freeze("actions_log_prob", self.transition.actions_log_prob)
            self._freeze("values", self.transition.values)
        return actions

    def process_env_step(self, obs: Any, rewards: Any, dones: Any, extras: Any) -> Any:
        if self._check.pending:
            self._freeze("rewards", rewards)
            self._freeze("dones", dones)
            if "time_outs" in extras:
                self._freeze("time_outs", extras["time_outs"])
            elif self._check.pending:
                self._rows["time_outs"].append(None)
        return super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs: Any) -> None:
        def bootstrap(module: Any, inputs: Any, output: Any) -> None:
            self._freeze("bootstrap", output)

        if self._check.pending:
            # Observe the actual final value. Never run the critic a second time.
            try:
                handle = self.critic.register_forward_hook(bootstrap)
            except Exception as exc:  # noqa: BLE001 - leave the original forward untouched
                self._rows.clear()
                self._check.error(exc)
            else:
                with handle:
                    super().compute_returns(obs)
                # The policy loss reads a separate, often standardized advantage tensor.
                self._freeze("advantages", self.storage.advantages, time_major=True)
                return
        super().compute_returns(obs)

    def _audit(self) -> Report:
        st, rows, n = self.storage, self._rows, self._envs
        steps = st.num_transitions_per_env
        scope = f"6.1.0 PPO rollout=1 steps={steps} envs={n}/{st.num_envs}"
        bootstrap = rows.pop("bootstrap", [])
        targets_at_compute = rows.pop("advantages", [])
        required = {"actions", "actions_log_prob", "values", "dones", "rewards", "time_outs"}
        if (
            (id(st), steps, st.num_envs, self.gamma, self.lam) != self._settings
            or st.step != steps
            or not required <= rows.keys()
            or any(len(column) != steps for column in rows.values())
        ):
            issue = Finding(
                "UNKNOWN", "rollout", reason="incomplete rollout or changed PPO settings"
            )
            return Report((issue,), scope)
        for name in sorted((required - {"time_outs"}) | {"returns", "advantages"}):
            shape = self._shapes["actions"] if name == "actions" else self._shapes["values"]
            actual = tuple(getattr(st, name).shape)
            if actual != (steps, *shape):
                return Report((_shape_error(name, actual, (steps, *shape)),), scope)
        for key in self._fields:
            shape = (steps, *self._shapes[f"obs:{key}"])
            actual = tuple(st.observations[key].shape)
            if actual != shape:
                return Report((_shape_error(f"obs:{key}", actual, shape),), scope)
        times = rows.pop("time_outs")
        raw = rows.pop("rewards")
        entry = {key: torch.stack(column) for key, column in rows.items()}
        done = entry["dones"]
        checks = [
            _compare("dones", done, st.dones[:, :n, 0]),
            _compare("values", entry["values"], st.values[:, :n]),
            _compare("actions", entry["actions"], st.actions[:, :n]),
            _compare("actions_log_prob", entry["actions_log_prob"], st.actions_log_prob[:, :n, 0]),
        ]
        if len(targets_at_compute) == 1:
            checks.append(_compare("advantages", targets_at_compute[0], st.advantages[:, :n]))
        else:
            checks.append(
                Finding("UNKNOWN", "advantages", reason="expected one target calculation")
            )
        for key in self._fields:
            checks.append(
                _compare("observations", entry[f"obs:{key}"], st.observations[key][:, :n], key)
            )
        # Stacking mixed dtypes would silently promote low-precision rewards.
        parts: dict[str, Any] = {
            "env": torch.stack(raw) if len({row.dtype for row in raw}) == 1 else raw
        }
        events = "unreported"
        # Some environments only supply the key on steps with a timeout.
        first = next((row for row in times if row is not None), None)
        if first is not None:
            blank = torch.zeros_like(first)
            flags = torch.stack([row if row is not None else blank for row in times]).to(
                self.device
            )
            # 6.1.0 compensates with the current transition's value, before GAE.
            parts["timeout"] = self.gamma * (entry["values"][..., 0] * flags)
            bad = ((flags != 0) & ((flags != 1) | (done != 1))).nonzero()
            if len(bad):
                t, e = bad[0].tolist()
                checks.append(
                    Finding(
                        "FAIL",
                        "time_outs",
                        f"env={e} t={t}",
                        reason="expected binary timeout flags set only on ending steps",
                    )
                )
                events = "invalid"
            else:
                events = str(flags.count_nonzero().item())
        rewards = st.rewards[:, :n]
        total = terms.check_arrays(terms=parts, rewards=rewards)
        # A declared event only exercises compensation when the adjustment
        # would be detectable above the sum check's numerical tolerance.
        if (
            "timeout" in parts
            and events != "invalid"
            and total.ok
            and all(f.status == "PASS" for f in checks if f.check in ("dones", "values"))
        ):
            threshold = torch.tensor(total.tolerance, dtype=torch.float64, device="cpu")
            if (parts["timeout"].abs().cpu() > threshold).any():
                checks.append(Finding("PASS", "time_outs", reason="timeout compensation verified"))
        if len(bootstrap) != 1:
            checks.append(Finding("UNKNOWN", "bootstrap", reason="expected one final critic call"))
        targets = gae.check_arrays(
            rewards=rewards,
            values=st.values[:, :n],
            returns=st.returns[:, :n],
            dones=st.dones[:, :n],
            last_values=bootstrap[0] if len(bootstrap) == 1 else None,
            gamma=self.gamma,
            gae_lambda=self.lam,
        )
        scope += f", obs_fields={len(self._fields)}, declared_timeouts={events}, storage, reward sum, GAE"
        return Report((*checks, *total.findings, *targets.findings), scope, targets.note)

    def update(self) -> Any:
        try:
            self._check.run(self._audit)
        finally:
            self._rows.clear()
        return super().update()
