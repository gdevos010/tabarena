"""Optimizer construction for the TabM training loop.

The TabM baseline optimizes with AdamW. This module makes the update rule a
hyperparameter so alternatives can be benchmarked against that baseline (see
:mod:`tabarena.models.tabm.study`).

Two orthogonal parameter splits apply, and keeping them orthogonal is what makes the
comparison fair:

* **Weight decay.** Biases are decay-free, everything else decays. This is the TabM
  baseline's split and it is held fixed across every optimizer, so an arm changes the
  update rule and nothing else.
* **Muon vs. auxiliary AdamW.** Muon orthogonalizes matrix-shaped updates and is only
  meant for hidden weight matrices; embeddings, the output head, and all gains and
  biases belong on AdamW. In ``tabm`` this is a module-type question rather than a
  tensor-rank one: ``LinearBatchEnsemble.r`` / ``.s`` are 2-D but are per-member
  scaling vectors, ``ElementwiseAffine.weight`` is a 2-D gain, and
  ``PiecewiseLinearEmbeddings`` holds both 2-D and 3-D embedding tensors. Selecting by
  ``ndim >= 2`` would sweep all of those into Muon; :func:`muon_weight_ids` walks the
  backbone's modules instead.

Every non-baseline optimizer lives behind a lazy import so ``tabarena[tabm]`` keeps
working without the study extra installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import nn

#: ``torch.optim`` classes usable as a drop-in for the AdamW baseline. All take the same
#: ``(params, lr=, betas=, weight_decay=)`` keywords and apply decoupled weight decay.
_TORCH_OPTIMIZERS = {
    "adamw": "AdamW",
    "nadam": "NAdam",
    "radam": "RAdam",
}

#: Optimizers from ``adam-atan2-pytorch``, keyed by class name.
_ADAM_ATAN2_OPTIMIZERS = {
    "adam_atan2": "AdamAtan2",
    "adopt_atan2": "AdoptAtan2",
}

#: Every supported value of the ``optimizer`` hyperparameter.
OPTIMIZERS = (*_TORCH_OPTIMIZERS, *_ADAM_ATAN2_OPTIMIZERS, "muon", "schedule_free_adamw")

#: Optimizers that carry their own implicit schedule and must be paired with
#: ``lr_schedule="constant"``. Schedule-free AdamW averages the iterates instead of
#: decaying the learning rate; layering an external decay on top defeats that.
SELF_SCHEDULING_OPTIMIZERS = ("schedule_free_adamw",)

#: Which parameters Muon may claim. ``"hidden"`` follows the upstream recommendation
#: (hidden weight matrices only); ``"hidden+head"`` adds the ensemble output head.
MUON_SCOPES = ("hidden", "hidden+head")

#: Muon's learning rate is in units of spectral norm per update, which is unrelated to
#: Adam's units, so it gets its own default rather than reusing ``lr``.
DEFAULT_MUON_LR = 0.02


def make_parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Split parameters into weight-decayed and decay-free groups.

    Following TabM's default optimisation setup, bias parameters are excluded from
    weight decay. The supported TabM architectures use no normalisation layers, so
    biases are the only decay-free parameters in practice.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if name.endswith("bias") else decay).append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def muon_weight_ids(model: nn.Module, *, include_head: bool) -> set[int]:
    """The ``id()`` of every parameter Muon should own, by module type.

    Walking ``model.backbone`` rather than the whole model is what keeps the numerical
    and categorical embedding tensors out: they live under ``model.num_module`` /
    ``model.cat_module`` and are matrix-shaped but are embeddings, not hidden weights.
    Within the backbone only the weight matrices of the linear layers qualify, which
    leaves out ``ElementwiseAffine`` gains and ``LinearBatchEnsemble``'s rank-one
    ``r`` / ``s`` factors.

    Args:
        model: a built ``tabm.TabM``.
        include_head: whether the ensemble output head's weight joins the Muon group.
            The head is very non-square (``d_block`` by ``n_classes``), which is where
            Muon's shape-dependent update scaling matters most, so the upstream
            recommendation is to leave it on AdamW.
    """
    import tabm
    from torch import nn

    matrix_layers = (nn.Linear, tabm.LinearEnsemble, tabm.LinearBatchEnsemble)
    ids = {id(module.weight) for module in model.backbone.modules() if isinstance(module, matrix_layers)}
    if include_head and model.output is not None:
        ids.add(id(model.output.weight))
    return ids


def _muon_param_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    muon_lr: float,
    muon_momentum: float,
    muon_scope: str,
) -> list[dict[str, Any]]:
    """Build the ``[muon, adam-decay, adam-no-decay]`` groups for ``MuonWithAuxAdam``.

    The auxiliary AdamW groups keep the baseline's decay split, so switching to Muon
    changes how the hidden matrices are updated and leaves the rest of the recipe alone.
    """
    if muon_scope not in MUON_SCOPES:
        raise ValueError(f"Unknown muon_scope {muon_scope!r}. Supported: {sorted(MUON_SCOPES)}.")

    claimed = muon_weight_ids(model, include_head=muon_scope == "hidden+head")
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, param in model.named_parameters():
        if id(param) in claimed:
            muon_params.append(param)
        elif name.endswith("bias"):
            adam_no_decay.append(param)
        else:
            adam_decay.append(param)

    if not muon_params:
        raise ValueError(
            "optimizer='muon' selected no parameters to orthogonalize, so the fit would silently "
            "reduce to plain Adam. This happens when the backbone holds no linear weight matrices; "
            "check arch_type and muon_scope."
        )

    groups: list[dict[str, Any]] = [
        {
            "params": muon_params,
            "lr": muon_lr,
            "momentum": muon_momentum,
            "weight_decay": weight_decay,
            "use_muon": True,
        }
    ]
    for params, group_weight_decay in ((adam_decay, weight_decay), (adam_no_decay, 0.0)):
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "betas": betas,
                    "eps": eps,
                    "weight_decay": group_weight_decay,
                    "use_muon": False,
                }
            )
    return groups


def build_optimizer(
    model: nn.Module,
    *,
    optimizer: str = "adamw",
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    muon_scope: str = "hidden",
    warmup_steps: int = 0,
) -> torch.optim.Optimizer:
    """Build the optimizer named by ``optimizer`` over ``model``'s parameters.

    ``betas`` and ``eps`` are passed to every Adam-family optimizer, including the ones
    whose own defaults differ (``adam-atan2-pytorch`` defaults to ``betas=(0.9, 0.99)``).
    Pinning them keeps an arm's difference from the baseline down to the update rule.

    Args:
        model: a built ``tabm.TabM``.
        optimizer: one of :data:`OPTIMIZERS`.
        lr: the learning rate for the Adam-family parameter groups.
        weight_decay: decoupled weight decay, applied to every group except biases.
        betas: the Adam-family exponential decay rates.
        eps: the Adam-family denominator epsilon. Ignored by the ``atan2`` optimizers,
            which exist specifically to remove it.
        muon_lr: the Muon group's learning rate, in units of spectral norm per update.
            Defaults to :data:`DEFAULT_MUON_LR`; ``lr`` is not a sensible fallback
            because the two live on different scales.
        muon_momentum: the Muon group's momentum.
        muon_scope: which parameters Muon claims; see :data:`MUON_SCOPES`.
        warmup_steps: the warm-up length for ``schedule_free_adamw``, which implements
            warm-up internally rather than through an external scheduler.
    """
    import torch

    if optimizer in _TORCH_OPTIMIZERS:
        cls = getattr(torch.optim, _TORCH_OPTIMIZERS[optimizer])
        return cls(make_parameter_groups(model, weight_decay), lr=lr, betas=betas, eps=eps)

    if optimizer in _ADAM_ATAN2_OPTIMIZERS:
        import adam_atan2_pytorch

        cls = getattr(adam_atan2_pytorch, _ADAM_ATAN2_OPTIMIZERS[optimizer])
        # decoupled_wd=False keeps `weight_decay` in AdamW's units: both apply
        # `p *= 1 - lr * weight_decay`, while decoupled_wd=True rescales it by 1/lr at
        # construction and would make the same number mean a different amount of decay.
        return cls(make_parameter_groups(model, weight_decay), lr=lr, betas=betas, decoupled_wd=False)

    if optimizer == "schedule_free_adamw":
        import schedulefree

        return schedulefree.AdamWScheduleFree(
            make_parameter_groups(model, weight_decay),
            lr=lr,
            betas=betas,
            eps=eps,
            warmup_steps=warmup_steps,
        )

    if optimizer == "muon":
        from muon import SingleDeviceMuonWithAuxAdam

        return SingleDeviceMuonWithAuxAdam(
            _muon_param_groups(
                model,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps,
                muon_lr=DEFAULT_MUON_LR if muon_lr is None else muon_lr,
                muon_momentum=muon_momentum,
                muon_scope=muon_scope,
            )
        )

    raise ValueError(f"Unknown optimizer {optimizer!r}. Supported: {sorted(OPTIMIZERS)}.")


def set_optimizer_mode(optimizer: torch.optim.Optimizer, *, training: bool) -> None:
    """Put a mode-switching optimizer into train or eval mode.

    Schedule-free optimizers keep two sets of iterates and expose the averaged weights
    (the ones worth evaluating and checkpointing) only in eval mode. Every other
    optimizer here has no mode, so this is a no-op for them.
    """
    switch = getattr(optimizer, "train" if training else "eval", None)
    if callable(switch):
        switch()
