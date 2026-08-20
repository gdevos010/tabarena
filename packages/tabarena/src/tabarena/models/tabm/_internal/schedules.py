"""Learning-rate schedules for the TabM training loop.

The TabM baseline trains at a constant learning rate and stops on validation patience.
This module makes the schedule a hyperparameter so alternatives can be benchmarked
against that baseline (see :mod:`tabarena.models.tabm.study`).

Two families are supported, behind one interface:

* **Horizon-based** (``warmup_cosine``, ``warmup_linear``, ``warmup_constant``, ``wsd``)
  step per optimizer step and need to know the total number of steps in advance.
  TabM's loop has no such horizon by default (``n_epochs`` defaults to a billion and
  patience decides when to stop), so these schedules require an explicit finite
  ``n_epochs``. :func:`resolve_total_steps` enforces that rather than letting a
  schedule silently flatten into a constant.
* **Horizon-free** (``constant``, ``plateau``) need no total. ``plateau`` reacts to the
  same per-epoch validation score that drives early stopping, which makes it the one
  decaying schedule that drops into the baseline protocol unchanged.

Warm-up is counted in optimizer steps, not epochs. Tabular fits often run many short
epochs (a 3k-row dataset at batch size 32 is ~94 steps per epoch), so an epoch-granular
warm-up would be far coarser than intended.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

#: Schedules that need to know the total number of optimizer steps up front.
HORIZON_SCHEDULES = ("warmup_constant", "warmup_cosine", "warmup_linear", "wsd")

#: Every supported value of the ``lr_schedule`` hyperparameter.
LR_SCHEDULES = ("constant", "plateau", *HORIZON_SCHEDULES)

LRScheduleName = Literal["constant", "plateau", "warmup_constant", "warmup_cosine", "warmup_linear", "wsd"]

#: ``n_epochs`` at or above this is treated as "no epoch budget was set". The TabM
#: default is 1e9; any real budget is orders of magnitude below this.
_UNBOUNDED_EPOCHS = 100_000


class LRSchedule:
    """A learning-rate schedule driven by the TabM training loop.

    The loop calls :meth:`on_batch_end` after every optimizer step and
    :meth:`on_epoch_end` after every validation score. Each subclass ignores the
    callback it does not use, so the loop stays free of schedule-specific branches.
    """

    def on_batch_end(self) -> None:
        """Advance a per-step schedule by one optimizer step."""

    def on_epoch_end(self, val_score: float) -> None:
        """Advance a per-epoch schedule with the epoch's validation score.

        Args:
            val_score: the epoch's validation score, where higher is better (the
                training loop's convention for every metric).
        """

    def current_lr(self) -> list[float]:
        """The current learning rate of each parameter group."""
        raise NotImplementedError


class _ConstantSchedule(LRSchedule):
    """No-op schedule: the optimizer's learning rates never change."""

    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer

    def current_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]


class _StepwiseSchedule(LRSchedule):
    """Per-step schedule backed by ``LambdaLR``.

    The multiplier is applied to every parameter group, so groups that start at
    different base learning rates (Muon's matrix group vs. its auxiliary Adam group)
    keep their ratio and share the schedule's shape.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, lr_lambda):
        import torch

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def on_batch_end(self) -> None:
        self.scheduler.step()

    def current_lr(self) -> list[float]:
        return self.scheduler.get_last_lr()


class _PlateauSchedule(LRSchedule):
    """Per-epoch schedule backed by ``ReduceLROnPlateau``.

    Driven by the same validation score as early stopping. Its ``patience`` must be
    shorter than the loop's early-stopping patience, otherwise training stops before
    the learning rate is ever reduced.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, *, factor: float, patience: int, min_lr_frac: float):
        import torch

        self.optimizer = optimizer
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",  # the loop's val_score is always higher-is-better
            factor=factor,
            patience=patience,
            min_lr=[group["lr"] * min_lr_frac for group in optimizer.param_groups],
        )

    def on_epoch_end(self, val_score: float) -> None:
        self.scheduler.step(val_score)

    def current_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]


def resolve_total_steps(*, schedule: str, n_epochs: int, steps_per_epoch: int) -> int | None:
    """The training horizon in optimizer steps, or ``None`` if training is unbounded.

    Args:
        schedule: the ``lr_schedule`` hyperparameter.
        n_epochs: the configured epoch budget.
        steps_per_epoch: optimizer steps per epoch (batches per epoch).

    Raises:
        ValueError: if ``schedule`` decays over a horizon but ``n_epochs`` was left at
            its unbounded default. A cosine or linear decay spread over a billion
            epochs is indistinguishable from a constant learning rate, so this is
            rejected rather than silently run.
    """
    if n_epochs < _UNBOUNDED_EPOCHS:
        return n_epochs * steps_per_epoch
    if schedule in HORIZON_SCHEDULES:
        raise ValueError(
            f"lr_schedule={schedule!r} decays over a fixed horizon, so it needs an explicit epoch "
            f"budget, but n_epochs={n_epochs} leaves training unbounded. Set n_epochs to the number "
            f"of epochs the schedule should span, or use a horizon-free schedule "
            f"({'constant'!r} / {'plateau'!r})."
        )
    return None


def resolve_warmup_steps(
    *,
    total_steps: int | None,
    warmup_frac: float,
    warmup_steps: int | None,
) -> int:
    """The number of warm-up steps, from either an absolute count or a fraction.

    Args:
        total_steps: the schedule horizon, or ``None`` for a horizon-free schedule.
        warmup_frac: warm-up length as a fraction of ``total_steps``.
        warmup_steps: an absolute warm-up length, which takes precedence over
            ``warmup_frac`` and is the only option available without a horizon.

    Raises:
        ValueError: if neither a horizon nor an absolute count is available, or if the
            arguments are out of range.
    """
    if warmup_steps is not None:
        if warmup_steps < 0:
            raise ValueError(f"lr_warmup_steps must be non-negative, got {warmup_steps}.")
        return warmup_steps
    if not 0.0 <= warmup_frac < 1.0:
        raise ValueError(f"lr_warmup_frac must be in [0, 1), got {warmup_frac}.")
    if total_steps is None:
        raise ValueError(
            "A horizon-free schedule cannot derive warm-up from lr_warmup_frac. "
            "Set lr_warmup_steps to an absolute number of optimizer steps instead."
        )
    return round(warmup_frac * total_steps)


def _warmup_multiplier(step: int, warmup_steps: int) -> float:
    """Linear ramp from ``1 / warmup_steps`` to ``1`` over the first ``warmup_steps`` steps.

    The ramp starts at a non-zero fraction of the peak so the first optimizer step still
    moves the parameters.
    """
    return (step + 1) / warmup_steps


def _decay_progress(step: int, first_decay_step: int, total_steps: int) -> float:
    """Fraction of the decay phase completed, clamped to ``[0, 1]``.

    The denominator counts the *gaps* between the decay phase's steps rather than the
    steps themselves, so progress reaches exactly ``1.0`` on the last step the loop
    actually takes (``total_steps - 1``) and the multiplier lands exactly on its floor.
    """
    return min(1.0, (step - first_decay_step) / max(1, total_steps - first_decay_step - 1))


def make_lr_lambda(
    *,
    schedule: str,
    total_steps: int,
    warmup_steps: int,
    final_lr_frac: float,
    decay_frac: float,
):
    """Build the per-step learning-rate multiplier for a horizon-based schedule.

    The returned callable maps a 0-based optimizer step to a multiplier on the
    parameter group's base learning rate.

    Args:
        schedule: one of :data:`HORIZON_SCHEDULES`.
        total_steps: the schedule horizon in optimizer steps.
        warmup_steps: length of the linear warm-up.
        final_lr_frac: the multiplier the decay ends at, as a fraction of the peak.
            ``0.0`` decays all the way to zero.
        decay_frac: for ``wsd`` only, the fraction of ``total_steps`` spent in the
            final decay phase; the steps between warm-up and decay run at the peak.
    """
    if schedule not in HORIZON_SCHEDULES:
        raise ValueError(f"{schedule!r} is not a horizon-based schedule (expected one of {HORIZON_SCHEDULES}).")
    if not 0.0 <= final_lr_frac <= 1.0:
        raise ValueError(f"lr_final_frac must be in [0, 1], got {final_lr_frac}.")
    if not 0.0 < decay_frac <= 1.0:
        raise ValueError(f"lr_decay_frac must be in (0, 1], got {decay_frac}.")
    if warmup_steps >= total_steps:
        raise ValueError(f"warm-up ({warmup_steps} steps) must be shorter than the horizon ({total_steps} steps).")

    span = 1.0 - final_lr_frac

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return _warmup_multiplier(step, warmup_steps)
        if schedule == "warmup_constant":
            return 1.0
        if schedule == "wsd":
            # Hold the peak until the trailing decay window opens, then decay linearly.
            decay_start = max(warmup_steps, total_steps - round(decay_frac * total_steps))
            if step < decay_start:
                return 1.0
            return final_lr_frac + span * (1.0 - _decay_progress(step, decay_start, total_steps))
        progress = _decay_progress(step, warmup_steps, total_steps)
        if schedule == "warmup_linear":
            return final_lr_frac + span * (1.0 - progress)
        # warmup_cosine
        return final_lr_frac + span * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_lr_schedule(
    optimizer: torch.optim.Optimizer,
    *,
    schedule: str,
    total_steps: int | None,
    warmup_steps: int,
    final_lr_frac: float = 0.0,
    decay_frac: float = 0.2,
    plateau_factor: float = 0.3,
    plateau_patience: int = 4,
) -> LRSchedule:
    """Build the :class:`LRSchedule` named by ``schedule``.

    Args:
        optimizer: the optimizer whose parameter groups the schedule drives.
        schedule: one of :data:`LR_SCHEDULES`.
        total_steps: the horizon from :func:`resolve_total_steps`.
        warmup_steps: the warm-up length from :func:`resolve_warmup_steps`.
        final_lr_frac: for horizon-based schedules, the end-of-decay multiplier.
        decay_frac: for ``wsd``, the fraction of the horizon spent decaying.
        plateau_factor: for ``plateau``, the multiplier applied on each reduction.
        plateau_patience: for ``plateau``, epochs without improvement before reducing.
            Must be smaller than the loop's early-stopping patience to have any effect.
    """
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"Unknown lr_schedule {schedule!r}. Supported: {sorted(LR_SCHEDULES)}.")
    if schedule == "constant":
        return _ConstantSchedule(optimizer)
    if schedule == "plateau":
        return _PlateauSchedule(
            optimizer,
            factor=plateau_factor,
            patience=plateau_patience,
            min_lr_frac=final_lr_frac,
        )
    assert total_steps is not None, "resolve_total_steps returns a horizon for every horizon-based schedule"
    return _StepwiseSchedule(
        optimizer,
        make_lr_lambda(
            schedule=schedule,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            final_lr_frac=final_lr_frac,
            decay_frac=decay_frac,
        ),
    )
