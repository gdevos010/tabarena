from __future__ import annotations

import numpy as np

from tabarena.models.tabm.model import TabMModel
from tabarena.models.utils import convert_numpy_dtypes
from tabarena.utils.config_utils import CustomAGConfigGenerator


def generate_single_config_tabm(rng):
    # taken from https://github.com/yandex-research/tabm/blob/main/exp/tabm-mini-piecewiselinear/adult/0-tuning.toml
    # discussed with the authors
    params = {
        "batch_size": "auto",
        "patience": 16,
        "amp": False,  # only for GPU, maybe we should change it to True?
        "arch_type": "tabm-mini",
        "tabm_k": 32,
        "gradient_clipping_norm": 1.0,
        # this makes it probably slower with numerical embeddings, and also more RAM intensive
        "share_training_batches": False,
        "lr": np.exp(rng.uniform(np.log(1e-4), np.log(3e-3))),
        "weight_decay": rng.choice(
            [0.0, np.exp(rng.uniform(np.log(1e-4), np.log(1e-1)))],
        ),
        "n_blocks": rng.choice([2, 3, 4, 5]),
        "d_block": rng.choice([i for i in range(128, 1024 + 1) if i % 16 == 0]),
        "dropout": rng.choice([0.0, rng.uniform(0.0, 0.5)]),
        # numerical embeddings
        "num_emb_type": "pwl",
        "d_embedding": rng.choice([i for i in range(8, 32 + 1) if i % 4 == 0]),
        "num_emb_n_bins": rng.integers(2, 128, endpoint=True),
    }

    return convert_numpy_dtypes(params)


def generate_configs_tabm(num_random_configs=200, seed=1234):
    rng = np.random.default_rng(seed)
    return [generate_single_config_tabm(rng) for _ in range(num_random_configs)]


def generate_single_config_tabm_expanded(rng):
    """Sample the dimensions where TabArena's space is narrower than the one TabM recommends.

    Three ranges differ from https://github.com/yandex-research/tabm (the ``TABM_SPACE``
    the authors recommend for TPE tuning), all in the direction of excluding smaller or
    faster models:

    * ``n_blocks``: upstream tunes ``[1, 5]``; TabArena starts at 2, so no single-block
      model is ever tried. TabArena's suite is dominated by datasets in the low thousands
      of rows, which is exactly where the smallest model can win.
    * ``d_block``: upstream tunes ``[64, 1024]``; TabArena starts at 128, ruling out the
      two narrowest widths.
    * ``lr``: upstream tunes up to ``5e-3``; TabArena stops at ``3e-3``.

    Returns only these three keys. The study layers them over a config drawn from
    :func:`generate_single_config_tabm`, so every other dimension stays paired between the
    two arms and the comparison isolates the widened ranges.
    """
    params = {
        "lr": np.exp(rng.uniform(np.log(1e-4), np.log(5e-3))),
        "n_blocks": rng.choice([1, 2, 3, 4, 5]),
        "d_block": rng.choice([i for i in range(64, 1024 + 1) if i % 16 == 0]),
    }
    return convert_numpy_dtypes(params)


def generate_configs_tabm_expanded(num_random_configs=200, seed=1234):
    """Sample :func:`generate_single_config_tabm_expanded` ``num_random_configs`` times."""
    rng = np.random.default_rng(seed)
    return [generate_single_config_tabm_expanded(rng) for _ in range(num_random_configs)]


gen_tabm = CustomAGConfigGenerator(
    model_cls=TabMModel,
    search_space_func=generate_configs_tabm,
    manual_configs=[{}],
)
