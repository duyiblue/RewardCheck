"""Use your own factories. The check closes the environment after one rollout."""

from my_project.training import make_callbacks, make_model

from rewardcheck.sb3 import check_gae


def test_rollout_gae():
    check_gae(make_model, callbacks=make_callbacks()).assert_ok()
