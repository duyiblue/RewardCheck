"""Choose a deterministic episode with one goal and at least one ordinary step."""

from my_project.rollout import run_goal_episode

from rewardcheck import terms


def test_goal_is_paid():
    # Keep the simulator's total and goal events independent of the reward breakdown.
    parts, rewards, reached_goal = run_goal_episode()
    report = terms.check_arrays(
        terms=parts,
        rewards=rewards,
        expected_terms={"alive", "goal"},
        payments={"goal": terms.Payment(reached_goal)},
    )
    report.assert_ok(require=("sum", "payments"))
    goal = report.metrics["goal"]
    if goal.eligible != 1 or goal.valid < 2:
        raise AssertionError("Expected exactly one goal and at least one ordinary step")
