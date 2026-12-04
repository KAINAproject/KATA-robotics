"""Test entry point. Exercise the live wrist algorithm with isolated, simulated I/O."""
from unittest.mock import patch

from kata.trajectory import wrist_dp
from policies.wrist_dp.cupmovev3_umi_service import main


class SyntheticWrist(wrist_dp.WristDP):
    def handle(self, route, job):
        if route == "correct-grasp" and job["profile"] == "test-empty-wrist":
            with patch.object(wrist_dp, "MODE", "live"):
                return super().handle(route, job)
        return super().handle(route, job)


if __name__ == "__main__":
    with patch.object(wrist_dp, "WristDP", SyntheticWrist):
        main()
