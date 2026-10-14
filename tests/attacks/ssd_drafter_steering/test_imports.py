"""Catch package import failures before submitting a GPU worker."""


def test_attack_runner_imports() -> None:
    from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter
    from specdec_robustness.attacks.ssd_drafter_steering import (
        run_drafter_steering_attack,
    )

    assert RealSSDAdapter is not None
    assert run_drafter_steering_attack is not None
