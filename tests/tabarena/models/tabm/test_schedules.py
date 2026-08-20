from __future__ import annotations

import math

import pytest

from tabarena.models.tabm._internal.schedules import (
    HORIZON_SCHEDULES,
    LR_SCHEDULES,
    make_lr_lambda,
    resolve_total_steps,
    resolve_warmup_steps,
)

torch = pytest.importorskip("torch")

TOTAL_STEPS = 100
WARMUP_STEPS = 10


def _curve(schedule: str, **kwargs) -> list[float]:
    lr_lambda = make_lr_lambda(
        schedule=schedule,
        total_steps=TOTAL_STEPS,
        warmup_steps=WARMUP_STEPS,
        final_lr_frac=kwargs.pop("final_lr_frac", 0.0),
        decay_frac=kwargs.pop("decay_frac", 0.2),
    )
    assert not kwargs
    return [lr_lambda(step) for step in range(TOTAL_STEPS)]


@pytest.mark.parametrize("schedule", HORIZON_SCHEDULES)
def test_warmup_ramps_to_the_peak(schedule: str) -> None:
    """Every horizon schedule ramps from a non-zero start to exactly the peak."""
    curve = _curve(schedule)
    warmup = curve[:WARMUP_STEPS]
    assert warmup[0] == pytest.approx(1 / WARMUP_STEPS)
    assert warmup[-1] == pytest.approx(1.0)
    assert warmup == sorted(warmup), "warm-up must be monotonically increasing"


@pytest.mark.parametrize("schedule", HORIZON_SCHEDULES)
def test_multiplier_never_exceeds_the_peak(schedule: str) -> None:
    assert max(_curve(schedule)) == pytest.approx(1.0)


@pytest.mark.parametrize("schedule", ["warmup_cosine", "warmup_linear", "wsd"])
@pytest.mark.parametrize("final_lr_frac", [0.0, 0.1])
def test_decay_is_monotone_and_lands_exactly_on_the_floor(schedule: str, final_lr_frac: float) -> None:
    """After warm-up the multiplier never increases and hits ``final_lr_frac`` on the last step."""
    curve = _curve(schedule, final_lr_frac=final_lr_frac)
    post_warmup = curve[WARMUP_STEPS:]
    assert post_warmup == sorted(post_warmup, reverse=True)
    assert curve[-1] == pytest.approx(final_lr_frac)


def test_warmup_constant_holds_the_peak() -> None:
    assert _curve("warmup_constant")[WARMUP_STEPS:] == [1.0] * (TOTAL_STEPS - WARMUP_STEPS)


def test_cosine_matches_the_closed_form() -> None:
    curve = _curve("warmup_cosine")
    for step in (WARMUP_STEPS, 40, 70, TOTAL_STEPS - 1):
        progress = (step - WARMUP_STEPS) / (TOTAL_STEPS - WARMUP_STEPS - 1)
        assert curve[step] == pytest.approx(0.5 * (1 + math.cos(math.pi * progress)))


def test_wsd_holds_the_peak_until_the_decay_window() -> None:
    """``wsd`` stays at the peak for everything but the trailing ``decay_frac``."""
    curve = _curve("wsd", decay_frac=0.2)
    decay_start = TOTAL_STEPS - int(0.2 * TOTAL_STEPS)
    assert curve[decay_start - 1] == pytest.approx(1.0)
    # The window opens at its own first step, so the drop shows from the next one on.
    assert curve[decay_start] == pytest.approx(1.0)
    assert curve[decay_start + 1] < 1.0


def test_zero_warmup_starts_at_the_peak() -> None:
    lr_lambda = make_lr_lambda(
        schedule="warmup_cosine", total_steps=TOTAL_STEPS, warmup_steps=0, final_lr_frac=0.0, decay_frac=0.2
    )
    assert lr_lambda(0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"final_lr_frac": 1.5}, "lr_final_frac"),
        ({"decay_frac": 0.0}, "lr_decay_frac"),
        ({"warmup_steps": TOTAL_STEPS}, "shorter than the horizon"),
        ({"schedule": "plateau"}, "not a horizon-based schedule"),
    ],
)
def test_invalid_schedule_arguments_are_rejected(kwargs: dict, match: str) -> None:
    defaults = {
        "schedule": "warmup_cosine",
        "total_steps": TOTAL_STEPS,
        "warmup_steps": WARMUP_STEPS,
        "final_lr_frac": 0.0,
        "decay_frac": 0.2,
    }
    with pytest.raises(ValueError, match=match):
        make_lr_lambda(**{**defaults, **kwargs})


@pytest.mark.parametrize("schedule", HORIZON_SCHEDULES)
def test_horizon_schedule_requires_an_epoch_budget(schedule: str) -> None:
    """An unbounded ``n_epochs`` would flatten a decay schedule into a constant one."""
    with pytest.raises(ValueError, match="needs an explicit epoch budget"):
        resolve_total_steps(schedule=schedule, n_epochs=1_000_000_000, steps_per_epoch=10)


@pytest.mark.parametrize("schedule", ["constant", "plateau"])
def test_horizon_free_schedules_accept_unbounded_training(schedule: str) -> None:
    assert resolve_total_steps(schedule=schedule, n_epochs=1_000_000_000, steps_per_epoch=10) is None


def test_total_steps_is_epochs_times_steps() -> None:
    assert resolve_total_steps(schedule="warmup_cosine", n_epochs=20, steps_per_epoch=7) == 140


def test_warmup_steps_from_fraction_and_absolute() -> None:
    assert resolve_warmup_steps(total_steps=200, warmup_frac=0.05, warmup_steps=None) == 10
    # An absolute count wins over the fraction, and is the only option without a horizon.
    assert resolve_warmup_steps(total_steps=200, warmup_frac=0.05, warmup_steps=3) == 3
    assert resolve_warmup_steps(total_steps=None, warmup_frac=0.05, warmup_steps=3) == 3


def test_warmup_without_horizon_or_absolute_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="lr_warmup_steps"):
        resolve_warmup_steps(total_steps=None, warmup_frac=0.05, warmup_steps=None)


@pytest.mark.parametrize(("warmup_frac", "warmup_steps"), [(1.0, None), (-0.1, None), (0.05, -1)])
def test_invalid_warmup_arguments_are_rejected(warmup_frac: float, warmup_steps: int | None) -> None:
    with pytest.raises(ValueError):
        resolve_warmup_steps(total_steps=200, warmup_frac=warmup_frac, warmup_steps=warmup_steps)


def test_every_schedule_name_is_buildable() -> None:
    """``LR_SCHEDULES`` and the builder's dispatch must not drift apart."""
    from tabarena.models.tabm._internal.schedules import build_lr_schedule

    for schedule in LR_SCHEDULES:
        param = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.AdamW([param], lr=0.1)
        built = build_lr_schedule(
            optimizer,
            schedule=schedule,
            total_steps=TOTAL_STEPS if schedule in HORIZON_SCHEDULES else None,
            warmup_steps=WARMUP_STEPS if schedule in HORIZON_SCHEDULES else 0,
        )
        lrs = built.current_lr()
        assert len(lrs) == 1
        assert 0.0 < lrs[0] <= 0.1


def test_unknown_schedule_is_rejected() -> None:
    from tabarena.models.tabm._internal.schedules import build_lr_schedule

    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        build_lr_schedule(optimizer, schedule="cosine", total_steps=100, warmup_steps=0)


def test_stepwise_schedule_drives_the_optimizer_lr() -> None:
    """``on_batch_end`` must actually move the optimizer's learning rate."""
    from tabarena.models.tabm._internal.schedules import build_lr_schedule

    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.zeros(2)
    optimizer = torch.optim.AdamW([param], lr=0.1)
    schedule = build_lr_schedule(
        optimizer, schedule="warmup_cosine", total_steps=TOTAL_STEPS, warmup_steps=WARMUP_STEPS
    )

    def step() -> None:
        # Mirror the training loop's order: optimizer first, then the schedule.
        optimizer.step()
        schedule.on_batch_end()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 / WARMUP_STEPS)
    for _ in range(WARMUP_STEPS - 1):
        step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    for _ in range(TOTAL_STEPS - WARMUP_STEPS):
        step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_plateau_schedule_reduces_on_a_flat_score() -> None:
    from tabarena.models.tabm._internal.schedules import build_lr_schedule

    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    schedule = build_lr_schedule(
        optimizer, schedule="plateau", total_steps=None, warmup_steps=0, plateau_factor=0.5, plateau_patience=1
    )
    for _ in range(5):
        schedule.on_epoch_end(0.5)  # a score that never improves
    assert optimizer.param_groups[0]["lr"] < 0.1


def test_plateau_holds_while_the_score_improves() -> None:
    from tabarena.models.tabm._internal.schedules import build_lr_schedule

    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    schedule = build_lr_schedule(
        optimizer, schedule="plateau", total_steps=None, warmup_steps=0, plateau_factor=0.5, plateau_patience=1
    )
    for step in range(5):
        schedule.on_epoch_end(0.5 + 0.1 * step)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
