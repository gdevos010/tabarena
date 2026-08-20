"""Studies of TabM's training recipe, architecture, and search space.

TabM's TabArena recipe optimizes with AdamW at a constant learning rate, embeds numerical
features with piecewise-linear embeddings over quantile bins, uses the ``tabm-mini``
architecture, and tunes over a search space narrower than the one TabM's authors
recommend. Each study below questions one of those choices, and each is built so the
answer is attributable to the one thing it varies:

* :data:`TABM_LR_STUDY` varies the learning-rate schedule, holding the optimizer at AdamW.
* :data:`TABM_OPTIMIZER_STUDY` varies the optimizer, holding the schedule constant, then
  crosses the two best-motivated changes.
* :data:`TABM_EMBEDDINGS_STUDY` varies the numerical embedding family and how the
  piecewise-linear one picks its bins.
* :data:`TABM_ARCH_STUDY` varies the TabM architecture between its three variants.
* :data:`TABM_SEARCH_SPACE_STUDY` widens the three search-space ranges where TabArena is
  narrower than upstream. Unlike the others it only means something under tuning.
* :data:`TABM_CAPACITY_STUDY` varies the ensemble size ``k``, which every TabArena config
  has pinned at 32. Read it as a Pareto curve rather than a winner: TabArena reports train
  and inference time alongside accuracy, and ``k`` moves all three.
* :data:`TABM_RECIPE_STUDY` screens the remaining settings that every config pins to one
  value, one arm per setting.
* :data:`TABM_THROUGHPUT_STUDY` varies the prediction batch size. Its arms are
  mathematically identical models, so their accuracy should match to float noise; what it
  measures is ``time_infer_s``, plus the per-epoch validation pass inside ``time_train_s``.

Every study carries a ``baseline`` arm reproducing today's recipe, so an arm is always
read against the thing it is trying to beat rather than only against its siblings.

The first two studies additionally fix an epoch budget, and carry a second reference arm,
``control``, that is the production recipe under that budget. **The epoch budget is the
reason they fix ``n_epochs``.** A cosine or linear
decay is a function of the total number of steps, and TabM's loop has no total: it runs
until patience expires. Two things follow. The budget has to be fixed
(``n_epochs=100``), and patience has to be loose enough that arms actually reach the end
of it (``patience=100``, which leaves early stopping in place as a safety net while
keeping best-epoch restore). A decay arm run under the production ``patience=16`` would
typically stop a third of the way into its schedule and be indistinguishable from
``warmup_constant``, which would make the study measure nothing.

That fixed budget is itself a change from production, which is why those two studies have
``control`` as well: ``baseline`` reproduces today's recipe exactly (unbounded epochs,
``patience=16``, constant learning rate) and ``control`` is the same recipe under the
fixed budget. ``control`` is what their other arms should be read against; ``baseline``
versus ``control`` prices the budget change on its own. The embedding, architecture, and
search-space studies need no budget, so they run the production recipe directly and
``baseline`` is their only reference arm.

One caveat to watch when reading results: the fit's ``time_limit`` can truncate an arm
before its budget is spent, since the loop stops once it projects that another epoch
would exceed the limit. A decayed arm truncated at epoch 40 of 100 never reaches its low
learning rates, which reads as "the schedule did not help" when the real cause is the
budget. Compare each arm's epoch counts against ``control`` on the large datasets before
concluding anything there, and raise the run's time limit rather than lowering
``n_epochs`` if the two diverge.

Every other setting is shared, so an arm differs from ``control`` only in the field it is
named for. Learning rates are deliberately *not* re-tuned per optimizer in the
default-config pass: that pass asks whether an optimizer is better as a drop-in. Muon's
learning rate lives on a different scale from Adam's (spectral norm per update, not
parameter units), so it is the one knob given its own sampler for the tuned pass.

Run them with ``Study.build_models()`` and evaluate with ``Study.eval_methods()``; see
:mod:`tabarena.studies` for how an arm becomes a separately scored method.
"""

from __future__ import annotations

import numpy as np

from tabarena.models.tabm.hpo import generate_configs_tabm, generate_configs_tabm_expanded
from tabarena.models.tabm.model import TabMModel
from tabarena.models.utils import convert_numpy_dtypes
from tabarena.studies import Arm, Study

#: The protocol the schedule-sensitive studies share. Fixing the budget is what makes a
#: decayed schedule well-defined; see the module docstring.
STUDY_BASE_CONFIG = {
    "n_epochs": 100,
    "patience": 100,
}

#: Today's production recipe: unbounded epochs stopped by patience, constant learning rate.
PRODUCTION_RECIPE = {
    "n_epochs": 1_000_000_000,
    "patience": 16,
}

_BASELINE_ARM = Arm(
    name="baseline",
    overrides=PRODUCTION_RECIPE,
    description="Today's TabArena recipe: AdamW, constant LR, patience-stopped.",
)

_CONTROL_ARM = Arm(
    name="control",
    description="AdamW at a constant LR under the study's fixed epoch budget.",
)

#: The reference arm for a study that already runs the production recipe: it needs no
#: overrides, so it is the study's default config.
_PRODUCTION_BASELINE_ARM = Arm(
    name="baseline",
    description="Today's TabArena recipe, unchanged.",
)


def generate_muon_lr_configs(num_configs: int, seed: int = 1234) -> list[dict]:
    """Sample Muon's learning rate, which the shared TabM search space does not cover.

    Muon's learning rate is in units of spectral norm per update, so it is unrelated to
    the Adam-scaled ``lr`` the shared space samples (that one still applies, to Muon's
    auxiliary AdamW group). The range brackets the upstream default of 0.02.
    """
    rng = np.random.default_rng(seed)
    return [
        convert_numpy_dtypes({"muon_lr": np.exp(rng.uniform(np.log(3e-3), np.log(1e-1)))}) for _ in range(num_configs)
    ]


TABM_LR_STUDY = Study(
    name="lr",
    model_cls=TabMModel,
    module=__name__,
    base_config=STUDY_BASE_CONFIG,
    search_space_func=generate_configs_tabm,
    arms=(
        _BASELINE_ARM,
        _CONTROL_ARM,
        Arm(
            name="warmup",
            overrides={"lr_schedule": "warmup_constant"},
            description="Warm-up with no decay. The control for the decay arms: without it, "
            "a cosine arm beating the constant arm cannot say which half did the work.",
        ),
        Arm(
            name="cosine",
            overrides={"lr_schedule": "warmup_cosine"},
            description="Linear warm-up, then cosine decay to zero.",
        ),
        Arm(
            name="linear",
            overrides={"lr_schedule": "warmup_linear"},
            description="Linear warm-up, then linear decay to zero.",
        ),
        Arm(
            name="wsd",
            overrides={"lr_schedule": "wsd", "lr_decay_frac": 0.2},
            description="Warmup-stable-decay: hold the peak, then decay over the last fifth. "
            "Spends most of the budget at the peak, unlike cosine.",
        ),
        Arm(
            name="plateau",
            overrides={"lr_schedule": "plateau", "plateau_factor": 0.3, "plateau_patience": 4},
            description="Decay on a validation plateau. The one decaying schedule that needs no "
            "epoch budget, so it is also the only one deployable under the production recipe.",
        ),
    ),
)


TABM_OPTIMIZER_STUDY = Study(
    name="optim",
    model_cls=TabMModel,
    module=__name__,
    base_config=STUDY_BASE_CONFIG,
    search_space_func=generate_configs_tabm,
    arms=(
        _BASELINE_ARM,
        _CONTROL_ARM,
        Arm(
            name="muon",
            overrides={"optimizer": "muon"},
            search_space_func=generate_muon_lr_configs,
            description="Muon on the hidden weight matrices, auxiliary AdamW on everything else.",
        ),
        Arm(
            name="muon-head",
            overrides={"optimizer": "muon", "muon_scope": "hidden+head"},
            search_space_func=generate_muon_lr_configs,
            description="Muon extended to the ensemble output head, which upstream advises against. "
            "Tests whether that advice holds for a k-member head.",
        ),
        Arm(
            name="adam-atan2",
            overrides={"optimizer": "adam_atan2"},
            description="AdamW with the atan2 update rule, which removes epsilon from the "
            "denominator and makes the update scale-invariant.",
        ),
        Arm(
            name="adopt-atan2",
            overrides={"optimizer": "adopt_atan2"},
            description="ADOPT with the same atan2 change. Decorrelates the second-moment "
            "estimate from the current gradient, removing Adam's beta2 convergence condition.",
        ),
        Arm(
            name="schedule-free",
            overrides={"optimizer": "schedule_free_adamw", "lr_warmup_frac": 0.05},
            description="Schedule-free AdamW: averages the iterates instead of decaying the LR. "
            "The only optimizer here that needs no epoch budget.",
        ),
        Arm(
            name="nadam",
            overrides={"optimizer": "nadam"},
            description="AdamW with Nesterov momentum. A cheap check that any win above is "
            "specific rather than just 'not plain AdamW'.",
        ),
        Arm(
            name="radam",
            overrides={"optimizer": "radam"},
            description="Rectified Adam, which warms up the adaptive term implicitly. Reads "
            "against the lr study's warmup arm.",
        ),
        Arm(
            name="muon-cosine",
            overrides={"optimizer": "muon", "lr_schedule": "warmup_cosine"},
            search_space_func=generate_muon_lr_configs,
            description="Muon crossed with cosine decay: Muon is normally reported with a decayed "
            "schedule, so a constant-LR Muon arm may understate it.",
        ),
        Arm(
            name="adam-atan2-cosine",
            overrides={"optimizer": "adam_atan2", "lr_schedule": "warmup_cosine"},
            description="The same cross for adam-atan2, to tell an optimizer effect apart from an "
            "optimizer-times-schedule interaction.",
        ),
    ),
)

#: Depth is pinned across the embedding arms because ``TabM.make`` resolves ``n_blocks``
#: from whether embeddings are present at all (2 with, 3 without). Left on "auto", the
#: ``none`` arm would silently be a deeper model than every other arm, and the study would
#: be comparing depth as much as embeddings. 2 is what the embedded arms resolve to
#: anyway, so pinning it changes only the ``none`` arm.
EMBEDDING_STUDY_BASE_CONFIG = {**PRODUCTION_RECIPE, "n_blocks": 2}


def generate_frequency_scale_configs(num_configs: int, seed: int = 1234) -> list[dict]:
    """Sample the periodic embeddings' frequency initialization scale.

    The embeddings paper reports this as the most sensitive hyperparameter of the periodic
    family, and the shared TabM search space has no dimension for it, so a periodic arm
    tuned only on the shared space would be tuned with its key knob pinned at a default.
    """
    rng = np.random.default_rng(seed)
    return [
        convert_numpy_dtypes({"num_emb_frequency_init_scale": np.exp(rng.uniform(np.log(0.01), np.log(10.0)))})
        for _ in range(num_configs)
    ]


TABM_EMBEDDINGS_STUDY = Study(
    name="emb",
    model_cls=TabMModel,
    module=__name__,
    base_config=EMBEDDING_STUDY_BASE_CONFIG,
    search_space_func=generate_configs_tabm,
    arms=(
        Arm(
            name="baseline",
            description="Piecewise-linear embeddings over quantile bins: today's default.",
        ),
        Arm(
            name="tree-bins",
            overrides={"num_emb_type": "pwl-tree"},
            description="The same embeddings over target-aware decision-tree bins. Places bin "
            "edges where the target changes rather than where the feature mass is. Costs one "
            "sklearn tree fit per numerical feature, so watch the fit time on wide data.",
        ),
        Arm(
            name="periodic",
            overrides={"num_emb_type": "periodic"},
            search_space_func=generate_frequency_scale_configs,
            description="PLR embeddings: random Fourier features, then linear and ReLU.",
        ),
        Arm(
            name="periodic-lite",
            overrides={"num_emb_type": "periodic-lite"},
            search_space_func=generate_frequency_scale_configs,
            description="PLR(lite): the same, with the linear layer shared across features. "
            "Much cheaper on wide data, so a tie with `periodic` is still a win.",
        ),
        Arm(
            name="linear-relu",
            overrides={"num_emb_type": "linear-relu"},
            description="Plain linear-plus-ReLU embeddings. The ablation floor: separates the "
            "benefit of embedding at all from the benefit of a particular family.",
        ),
        Arm(
            name="none",
            overrides={"num_emb_type": "none"},
            description="Scalar features straight into the backbone. Prices the embeddings.",
        ),
    ),
)


TABM_ARCH_STUDY = Study(
    name="arch",
    model_cls=TabMModel,
    module=__name__,
    base_config=PRODUCTION_RECIPE,
    search_space_func=generate_configs_tabm,
    arms=(
        _PRODUCTION_BASELINE_ARM,
        Arm(
            name="tabm",
            overrides={"arch_type": "tabm"},
            description="The full BatchEnsemble architecture. Upstream's README calls this the "
            "default and expects it to perform best in most cases, but TabArena has only ever "
            "benchmarked tabm-mini, so the claim is untested here.",
        ),
        Arm(
            name="packed",
            overrides={"arch_type": "tabm-packed"},
            description="k fully independent MLPs, sharing only the embeddings. The most "
            "expensive arm by far: the backbone holds k copies of every weight matrix, so at "
            "k=32 it is ~32x the backbone parameters and memory of the other two.",
        ),
    ),
)


TABM_SEARCH_SPACE_STUDY = Study(
    name="space",
    model_cls=TabMModel,
    module=__name__,
    base_config=PRODUCTION_RECIPE,
    search_space_func=generate_configs_tabm,
    # Both arms are identical at their default config: the arms differ only in what they
    # sample, so comparing them without tuning would burn a run on two copies of the same
    # model.
    min_configs=25,
    arms=(
        _PRODUCTION_BASELINE_ARM,
        Arm(
            name="expanded",
            search_space_func=generate_configs_tabm_expanded,
            description="Widen lr, n_blocks, and d_block to the ranges TabM's authors "
            "recommend. TabArena's space is narrower on all three, and always in the "
            "direction of excluding the smaller, faster models that suit its many small "
            "datasets.",
        ),
    ),
)


TABM_CAPACITY_STUDY = Study(
    name="capacity",
    model_cls=TabMModel,
    module=__name__,
    base_config=PRODUCTION_RECIPE,
    search_space_func=generate_configs_tabm,
    arms=(
        _PRODUCTION_BASELINE_ARM,
        Arm(
            name="k1",
            overrides={"tabm_k": 1},
            description="A single MLP. The floor that prices the ensemble: every other arm's "
            "gain over this one is what TabM's ensembling actually buys.",
        ),
        Arm(name="k8", overrides={"tabm_k": 8}, description="An eighth of the default ensemble."),
        Arm(name="k16", overrides={"tabm_k": 16}, description="Half the default ensemble."),
        Arm(name="k64", overrides={"tabm_k": 64}, description="Twice the default ensemble."),
    ),
)


TABM_RECIPE_STUDY = Study(
    name="recipe",
    model_cls=TabMModel,
    module=__name__,
    base_config=PRODUCTION_RECIPE,
    search_space_func=generate_configs_tabm,
    arms=(
        _PRODUCTION_BASELINE_ARM,
        Arm(
            name="shared-batches",
            overrides={"share_training_batches": True},
            description="Feed every submodel the same minibatch instead of an independent "
            "permutation each. Cheaper per epoch and lighter on memory; the question is what "
            "the lost sample diversity costs the ensemble.",
        ),
        Arm(
            name="no-clipping",
            overrides={"gradient_clipping_norm": "none"},
            description="Drop gradient clipping, which is what TabM's own example does. "
            "TabArena pins it at 1.0, a divergence from upstream that has never been tested. "
            "Expect this arm to tie with the baseline on much of the suite: at the default "
            "learning rate the gradient norm often stays well under 1.0, so the clip never "
            "binds. It should separate on the high-learning-rate end of the search space, "
            "which makes it more interesting tuned than at the default config.",
        ),
        Arm(
            name="avg-logits",
            overrides={"average_logits": True},
            description="Average the k submodels in logit space rather than probability space. "
            "Changes log-loss and AUC without changing which class wins, so read it on the "
            "probabilistic metrics; it is a no-op on regression tasks.",
        ),
        Arm(
            name="beta2-95",
            overrides={"betas": (0.9, 0.95)},
            description="A shorter second-moment memory than AdamW's 0.999 default.",
        ),
        Arm(
            name="beta2-99",
            overrides={"betas": (0.9, 0.99)},
            description="The midpoint, and the default the atan2 optimizers ship with.",
        ),
    ),
)


TABM_THROUGHPUT_STUDY = Study(
    name="throughput",
    model_cls=TabMModel,
    module=__name__,
    base_config=PRODUCTION_RECIPE,
    search_space_func=generate_configs_tabm,
    arms=(
        _PRODUCTION_BASELINE_ARM,
        Arm(
            name="eval-2x",
            overrides={"eval_batch_size_multiplier": 2.0},
            description="Predict at twice the train batch size.",
        ),
        Arm(
            name="eval-4x",
            overrides={"eval_batch_size_multiplier": 4.0},
            description="Four times.",
        ),
        Arm(
            name="eval-8x",
            overrides={"eval_batch_size_multiplier": 8.0},
            description="Eight times. Watch the memory estimate here: it budgets prediction at "
            "the training cost per element, so a large multiplier buys speed by taking VRAM "
            "budget away from parallel fold fitting. That trade is the finding.",
        ),
    ),
)


#: Every study defined here, by name.
TABM_STUDIES = {
    study.name: study
    for study in (
        TABM_LR_STUDY,
        TABM_OPTIMIZER_STUDY,
        TABM_EMBEDDINGS_STUDY,
        TABM_ARCH_STUDY,
        TABM_SEARCH_SPACE_STUDY,
        TABM_CAPACITY_STUDY,
        TABM_RECIPE_STUDY,
        TABM_THROUGHPUT_STUDY,
    )
}
