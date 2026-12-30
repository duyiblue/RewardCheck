"""Replace the prompt and answers with a synthetic pair your scorer can grade offline."""

from my_project.rewards import scale_rewards, score

from rewardcheck.trl import check_grpo


def test_correct_answer_wins():
    prompt = "2 + 2 = ?"
    check_grpo(
        {prompt: ["4", "5"]},
        reward=score,
        scale_rewards=scale_rewards,
        prefer=(prompt, 0, 1),  # Answer 0 must beat answer 1.
    ).assert_ok()
