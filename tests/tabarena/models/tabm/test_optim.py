from __future__ import annotations

import pytest

from tabarena.models.tabm._internal.optim import (
    MUON_SCOPES,
    OPTIMIZERS,
    build_optimizer,
    make_parameter_groups,
    muon_weight_ids,
    set_optimizer_mode,
)

torch = pytest.importorskip("torch")
tabm = pytest.importorskip("tabm")
rtdl_num_embeddings = pytest.importorskip("rtdl_num_embeddings")

ARCH_TYPES = ["tabm-mini", "tabm", "tabm-packed"]

#: Optimizers that need the ``tabarena[tabm-study]`` extra; skipped when it is absent.
_EXTRA_MODULE_BY_OPTIMIZER = {
    "adam_atan2": "adam_atan2_pytorch",
    "adopt_atan2": "adam_atan2_pytorch",
    "muon": "muon",
    "schedule_free_adamw": "schedulefree",
}


def _build_model(arch_type: str = "tabm-mini", *, num_embeddings: bool = True, k: int = 4):
    """A small TabM with numerical embeddings, two categorical features, and a 2-class head."""
    embeddings = None
    if num_embeddings:
        bins = rtdl_num_embeddings.compute_bins(torch.randn(200, 5), n_bins=8)
        embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(bins, d_embedding=6, activation=False, version="B")
    return tabm.TabM.make(
        n_num_features=5,
        cat_cardinalities=[3, 4],
        d_out=2,
        num_embeddings=embeddings,
        d_block=32,
        arch_type=arch_type,
        k=k,
    )


def _named(model, ids: set[int]) -> set[str]:
    return {name for name, param in model.named_parameters() if id(param) in ids}


@pytest.mark.parametrize("arch_type", ARCH_TYPES)
def test_muon_claims_only_backbone_weight_matrices(arch_type: str) -> None:
    """Embeddings, gains, biases, and the head stay on AdamW.

    The distinction cannot be made by tensor rank: ``LinearBatchEnsemble.r`` / ``.s``
    and ``ElementwiseAffine.weight`` are all 2-D, and the piecewise-linear embedding
    holds both a 2-D and a 3-D tensor.
    """
    model = _build_model(arch_type)
    claimed = _named(model, muon_weight_ids(model, include_head=False))

    assert claimed == {name for name in claimed if name.startswith("backbone.blocks.")}
    assert claimed, f"{arch_type}: no hidden weight matrix was selected"
    for name in ("num_module", "output", "backbone.affine", ".r", ".s"):
        assert not any(name in claimed_name for claimed_name in claimed), f"{name} leaked into the Muon group"
    assert not any(claimed_name.endswith("bias") for claimed_name in claimed)


@pytest.mark.parametrize("arch_type", ARCH_TYPES)
def test_muon_head_scope_adds_exactly_the_head_weight(arch_type: str) -> None:
    model = _build_model(arch_type)
    hidden = muon_weight_ids(model, include_head=False)
    with_head = muon_weight_ids(model, include_head=True)
    assert _named(model, with_head - hidden) == {"output.weight"}


def test_muon_ignores_embeddings_that_look_like_matrices() -> None:
    """The numerical embedding's 2-D and 3-D tensors must not reach Muon."""
    model = _build_model("tabm-mini")
    embedding_names = {name for name, _ in model.named_parameters() if name.startswith("num_module")}
    assert embedding_names, "the fixture is meant to build a model with numerical embeddings"
    assert not embedding_names & _named(model, muon_weight_ids(model, include_head=True))


def test_parameter_groups_exempt_biases_from_weight_decay() -> None:
    model = _build_model("tabm-mini")
    decay, no_decay = make_parameter_groups(model, weight_decay=0.1)
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0
    n_biases = sum(1 for name, _ in model.named_parameters() if name.endswith("bias"))
    assert len(no_decay["params"]) == n_biases
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def _skip_without_extra(optimizer: str) -> None:
    module = _EXTRA_MODULE_BY_OPTIMIZER.get(optimizer)
    if module is not None:
        pytest.importorskip(module, reason=f"{optimizer} needs the tabarena[tabm-study] extra")


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_every_optimizer_builds_and_steps(optimizer: str) -> None:
    """One optimizer step must change the parameters and leave them finite."""
    _skip_without_extra(optimizer)
    torch.manual_seed(0)
    model = _build_model("tabm-mini")
    built = build_optimizer(model, optimizer=optimizer, lr=1e-3, weight_decay=1e-4, warmup_steps=1)
    set_optimizer_mode(built, training=True)

    before = [param.detach().clone() for param in model.parameters()]
    x_num, x_cat = torch.randn(8, 5), torch.randint(0, 3, (8, 2))
    model(x_num, x_cat).sum().backward()
    built.step()

    after = list(model.parameters())
    assert all(torch.isfinite(param).all() for param in after)
    assert any(not torch.equal(old, new) for old, new in zip(before, after, strict=True))


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_every_optimizer_covers_all_parameters(optimizer: str) -> None:
    """No parameter may be dropped on the floor by the grouping."""
    _skip_without_extra(optimizer)
    model = _build_model("tabm-mini")
    built = build_optimizer(model, optimizer=optimizer, lr=1e-3, weight_decay=1e-4, warmup_steps=1)
    grouped = {id(param) for group in built.param_groups for param in group["params"]}
    assert grouped == {id(param) for param in model.parameters()}


@pytest.mark.parametrize("arch_type", ARCH_TYPES)
@pytest.mark.parametrize("muon_scope", MUON_SCOPES)
def test_muon_groups_split_by_scope_and_decay(arch_type: str, muon_scope: str) -> None:
    pytest.importorskip("muon", reason="needs the tabarena[tabm-study] extra")
    model = _build_model(arch_type)
    built = build_optimizer(model, optimizer="muon", lr=1e-3, weight_decay=0.1, muon_scope=muon_scope, muon_lr=0.02)
    muon_groups = [group for group in built.param_groups if group["use_muon"]]
    adam_groups = [group for group in built.param_groups if not group["use_muon"]]

    assert len(muon_groups) == 1
    assert muon_groups[0]["lr"] == 0.02
    expected = muon_weight_ids(model, include_head=muon_scope == "hidden+head")
    assert {id(param) for param in muon_groups[0]["params"]} == expected
    # The auxiliary Adam side keeps the baseline's decay split.
    assert sorted(group["weight_decay"] for group in adam_groups) == [0.0, 0.1]
    assert all(group["lr"] == 1e-3 for group in adam_groups)


def test_muon_rejects_a_configuration_that_selects_nothing() -> None:
    """A Muon arm that silently degenerates into Adam would be an invisible no-op."""
    pytest.importorskip("muon", reason="needs the tabarena[tabm-study] extra")
    model = _build_model("tabm-mini")
    model.backbone = torch.nn.Module()  # a backbone with no linear layers
    with pytest.raises(ValueError, match="selected no parameters to orthogonalize"):
        build_optimizer(model, optimizer="muon", lr=1e-3, weight_decay=0.0)


def test_unknown_muon_scope_is_rejected() -> None:
    pytest.importorskip("muon", reason="needs the tabarena[tabm-study] extra")
    model = _build_model("tabm-mini")
    with pytest.raises(ValueError, match="Unknown muon_scope"):
        build_optimizer(model, optimizer="muon", lr=1e-3, weight_decay=0.0, muon_scope="everything")


def test_unknown_optimizer_is_rejected() -> None:
    model = _build_model("tabm-mini")
    with pytest.raises(ValueError, match="Unknown optimizer"):
        build_optimizer(model, optimizer="adam", lr=1e-3, weight_decay=0.0)


def test_schedule_free_mode_switch_swaps_the_iterates() -> None:
    """Eval mode must expose different (averaged) weights than train mode.

    The training loop relies on this: it scores and checkpoints in eval mode so the
    restored best model is the averaged iterate, not the raw one.
    """
    pytest.importorskip("schedulefree", reason="needs the tabarena[tabm-study] extra")
    torch.manual_seed(0)
    model = _build_model("tabm-mini")
    built = build_optimizer(model, optimizer="schedule_free_adamw", lr=1e-2, weight_decay=0.0, warmup_steps=1)

    set_optimizer_mode(built, training=True)
    for _ in range(3):
        built.zero_grad()
        model(torch.randn(8, 5), torch.randint(0, 3, (8, 2))).sum().backward()
        built.step()

    train_weights = [param.detach().clone() for param in model.parameters()]
    set_optimizer_mode(built, training=False)
    assert any(not torch.equal(old, new) for old, new in zip(train_weights, model.parameters(), strict=True))


def test_set_optimizer_mode_is_a_no_op_for_plain_optimizers() -> None:
    model = _build_model("tabm-mini")
    built = build_optimizer(model, optimizer="adamw", lr=1e-3, weight_decay=0.0)
    before = [param.detach().clone() for param in model.parameters()]
    set_optimizer_mode(built, training=True)
    set_optimizer_mode(built, training=False)
    assert all(torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True))
