from __future__ import annotations

import pytest

from tabarena.models.tabm._internal.embeddings import (
    BINNED_NUM_EMB_TYPES,
    NUM_EMB_TYPES,
    build_num_embeddings,
    compute_num_emb_bins,
)

torch = pytest.importorskip("torch")
rtdl_num_embeddings = pytest.importorskip("rtdl_num_embeddings")
tabm = pytest.importorskip("tabm")

N_FEATURES = 6
D_EMBEDDING = 8
N_BINS = 12


@pytest.fixture
def data():
    """Features with a target that depends on the first feature, so tree bins have signal."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(400, N_FEATURES, generator=generator)
    y = (x[:, 0] > 0).long()
    return x, y


def _build(num_emb_type: str, data, **kwargs):
    x, y = data
    return build_num_embeddings(
        num_emb_type,
        x_num_train=x,
        y_train=y,
        regression=False,
        d_embedding=D_EMBEDDING,
        n_bins=N_BINS,
        **kwargs,
    )


@pytest.mark.parametrize("num_emb_type", NUM_EMB_TYPES)
def test_every_type_builds_with_the_requested_output_shape(num_emb_type: str, data) -> None:
    embeddings = _build(num_emb_type, data)
    if num_emb_type == "none":
        assert embeddings is None
        return
    assert tuple(embeddings.get_output_shape()) == (N_FEATURES, D_EMBEDDING)


@pytest.mark.parametrize("num_emb_type", [t for t in NUM_EMB_TYPES if t != "none"])
def test_every_type_embeds_a_batch(num_emb_type: str, data) -> None:
    x, _ = data
    embeddings = _build(num_emb_type, data)
    out = embeddings(x[:16])
    assert out.shape == (16, N_FEATURES, D_EMBEDDING)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("num_emb_type", [t for t in NUM_EMB_TYPES if t != "none"])
def test_every_type_is_accepted_by_tabm(num_emb_type: str, data) -> None:
    """``tabm.TabM`` type-checks ``num_embeddings`` against its own supported union."""
    model = tabm.TabM.make(
        n_num_features=N_FEATURES,
        cat_cardinalities=[3],
        d_out=2,
        num_embeddings=_build(num_emb_type, data),
        d_block=16,
        k=2,
    )
    out = model(torch.randn(4, N_FEATURES), torch.randint(0, 3, (4, 1)))
    assert out.shape == (4, 2, 2)


@pytest.mark.parametrize("num_emb_type", BINNED_NUM_EMB_TYPES)
def test_binned_types_build_piecewise_linear_embeddings(num_emb_type: str, data) -> None:
    embeddings = _build(num_emb_type, data)
    assert isinstance(embeddings, rtdl_num_embeddings.PiecewiseLinearEmbeddings)
    # tabm.TabM rejects the version="A" variant, whose linear0 is None.
    assert embeddings.linear0 is not None


def _bins(num_emb_type: str, data) -> list[list[float]]:
    x, y = data
    return [
        tensor.tolist()
        for tensor in compute_num_emb_bins(num_emb_type, x_num_train=x, y_train=y, regression=False, n_bins=N_BINS)
    ]


def test_tree_bins_differ_from_quantile_bins(data) -> None:
    """``pwl-tree`` is only worth an arm if the target actually moves the bin edges."""
    assert _bins("pwl", data) != _bins("pwl-tree", data)


def test_tree_bins_land_on_the_true_decision_boundary(data) -> None:
    """The fixture's target flips at ``x[:, 0] == 0``, and the tree finds that edge.

    Quantile bins cannot: they place edges by feature mass, so the closest one lands
    wherever the distribution happens to put it.
    """
    tree_interior = _bins("pwl-tree", data)[0][1:-1]
    quantile_interior = _bins("pwl", data)[0][1:-1]
    assert min(abs(edge) for edge in tree_interior) < 0.02
    assert min(abs(edge) for edge in quantile_interior) > min(abs(edge) for edge in tree_interior)


def test_tree_bins_stop_splitting_a_fully_explained_feature(data) -> None:
    """One split separates the fixture's target, so feature 0 needs fewer edges, not more.

    The uninformative features never reach a pure leaf, so their trees keep splitting until
    the leaf-size limit stops them. That asymmetry is the point of target-aware bins: budget
    goes where the target actually needs resolving.
    """
    edges = [len(feature_bins) for feature_bins in _bins("pwl-tree", data)]
    assert edges[0] < min(edges[1:])


def test_quantile_bins_ignore_the_target(data) -> None:
    """The contrast that makes the arm meaningful: only the tree variant is target-aware."""
    x, y = data
    same = compute_num_emb_bins("pwl", x_num_train=x, y_train=y, regression=False, n_bins=N_BINS)
    flipped = compute_num_emb_bins("pwl", x_num_train=x, y_train=1 - y, regression=False, n_bins=N_BINS)
    assert [t.tolist() for t in same] == [t.tolist() for t in flipped]


def test_tree_bins_require_targets(data) -> None:
    x, _ = data
    with pytest.raises(ValueError, match="needs y_train"):
        build_num_embeddings(
            "pwl-tree",
            x_num_train=x,
            y_train=None,
            regression=False,
            d_embedding=D_EMBEDDING,
            n_bins=N_BINS,
        )


def test_lite_periodic_is_smaller_than_full_periodic(data) -> None:
    """The lite variant shares its linear layer across features; that is the whole point."""
    full = sum(p.numel() for p in _build("periodic", data).parameters())
    lite = sum(p.numel() for p in _build("periodic-lite", data).parameters())
    assert lite < full


def test_frequency_init_scale_changes_the_embedding(data) -> None:
    """The knob the study samples must actually reach the module."""
    x, _ = data
    torch.manual_seed(0)
    small = _build("periodic", data, frequency_init_scale=0.01)(x[:8])
    torch.manual_seed(0)
    large = _build("periodic", data, frequency_init_scale=10.0)(x[:8])
    assert not torch.allclose(small, large)


def test_n_frequencies_changes_the_parameter_count(data) -> None:
    few = sum(p.numel() for p in _build("periodic", data, n_frequencies=8).parameters())
    many = sum(p.numel() for p in _build("periodic", data, n_frequencies=64).parameters())
    assert few < many


def test_unknown_type_is_rejected(data) -> None:
    with pytest.raises(ValueError, match="Unknown num_emb_type"):
        _build("plr", data)
