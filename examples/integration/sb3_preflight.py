"""Use your own factories. The check closes the environment after one rollout."""

from my_project.training import make_callbacks, make_model

from rewardcheck.sb3 import check_rollout


def test_first_rollout():
    report = check_rollout(make_model, callbacks=make_callbacks())
    report.assert_ok(require=("gae", "returns", "policy_inputs"))
