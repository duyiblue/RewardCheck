# Test your own project

Copy one of the Python files into your project's test directory as
`test_rewardcheck.py`. Replace the `my_project` imports with your project's code.
Run `python -m pytest -q tests/test_rewardcheck.py` in its normal environment.
Once the test passes, make the suggested change locally, confirm pytest fails,
then undo the change. Commit the passing test so the same check runs in CI.
No pytest plugin is required.

| Template | What to supply | Try breaking it |
|---|---|---|
| [SB3](sb3_preflight.py) | A disposable standard PPO or A2C model and fresh callbacks. The check closes its environment. | Change a return or inject a NaN into `log_probs` in `_on_rollout_end`. |
| [TRL](trl_preflight.py) | An offline scorer, the project's reward scaling, and two answers whose order you know. Include any [required data columns and weights](../../docs/README.md#bring-your-own-scorer). | Reverse the scorer's comparison. |
| [Reward terms](reward_terms.py) | A deterministic rollout returning weighted contributions, the actual total and an independent goal flag per step. Adapt the term names and expected goal count to your task. | Remove the bonus from both the breakdown and total while keeping the goal event. |

For [CleanRL PPO](cleanrl_ppo.py.txt), paste the snippet immediately after
`returns = advantages + values` inside the training loop. It stops training if
the first complete rollout fails the GAE check or lacks evidence. The snippet
assumes a fresh single-process run with `global_step` starting at zero.
