"""Run the copied tests in a downstream project before and after breaking its code."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

import rewardcheck

TEMPLATES = Path(__file__).parents[1] / "examples" / "integration"


def run(root, template, module, source, failure=None):
    package = root / "my_project"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").touch()
    (package / f"{module}.py").write_text(dedent(source))
    shutil.copyfile(TEMPLATES / template, root / "test_rewardcheck.py")
    # -B prevents Python caching a same-length mutation such as == to !=.
    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "--tb=short", "--color=no"],
        cwd=root,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(rewardcheck.__file__).parents[1]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    assert done.returncode == (1 if failure else 0), done.stdout
    assert (failure or "1 passed") in done.stdout, done.stdout


def test_missing_payment_fails_even_when_the_total_matches(tmp_path):
    project = tmp_path, "reward_terms.py", "rollout"
    code = """
        def run_goal_episode():
            events = [False, True]
            goal = [int(hit) for hit in events]
            total = [1 + bonus for bonus in goal]
            return {"alive": [1] * len(events), "goal": goal}, total, events
    """
    run(*project, code)
    run(*project, code.replace("int(hit)", "0"), "FAIL reward_payment env=0 t=1")
    run(*project, code.replace("True", "False"), "UNKNOWN reward_payment")
    run(*project, code.replace("False", "True"), "Expected exactly one goal")
    run(*project, code.replace("[False, True]", "[True]"), "at least one ordinary step")


@pytest.mark.sb3
def test_sb3_template_checks_gae_and_the_inputs_consumed_by_training(tmp_path):
    project = tmp_path, "sb3_preflight.py", "training"
    code = """
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback

        def make_model():
            return PPO("MlpPolicy", "CartPole-v1", n_steps=8, batch_size=8, seed=23, device="cpu")

        class Bonus(BaseCallback):
            def _on_step(self):
                return True

            def _on_rollout_end(self):
                pass

        def make_callbacks():
            return [Bonus()]
    """
    run(*project, code)
    late = code.replace("pass", "self.model.rollout_buffer.rewards[3, 0] += 0.5")
    run(*project, late, "FAIL gae_local env=0 t=3")
    for name in ("returns", "actions", "log_probs"):
        edit = f"self.model.rollout_buffer.{name}[3, 0] = float('nan')"
        run(*project, code.replace("pass", edit), f"FAIL {name} env=0 t=3")


@pytest.mark.trl
def test_reversing_the_project_scorer_fails(tmp_path):
    project = tmp_path, "trl_preflight.py", "rewards"
    code = """
        scale_rewards = "group"

        def score(completions, **kwargs):
            return [float(answer == "4") for answer in completions]
    """
    run(*project, code)
    run(*project, code.replace("==", "!="), "FAIL preference group=0 answer=0")
