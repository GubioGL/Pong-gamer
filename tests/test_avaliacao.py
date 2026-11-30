import pytest

from avaliacao import match_env, match_stats, verdict
from games.pong.env import PongEnv


def test_idle_player_loses_a_21_point_match():
    stats = match_stats(lambda o: PongEnv.STAY, episodes=2)
    assert stats["conceded"] == 21
    assert stats["point_diff"] == stats["scored"] - 21
    assert stats["win_rate"] == 0 and stats["truncated"] == 0


def test_match_length_is_21_points():
    assert match_env(0).cfg.points_to_win == 21


@pytest.mark.parametrize("diffs, level", [
    ([20] * 4, "inconclusive"), ([-21] * 5, "0"), ([-5] * 5, "1"), ([5] * 5, "2"),
    ([12] * 5, "3"), ([16] * 5, "4"), ([19] * 5, "5"), ([-20, -20, 20, 20, 20], "1"),
])
def test_verdict_levels(diffs, level):
    assert verdict(diffs, random_diff=-21, rule_diff=10)["level"].startswith(level)
