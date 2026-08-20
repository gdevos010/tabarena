from __future__ import annotations

import pytest

from tabarena.models.tabm._internal._tabm_internal import KNOWN_CONFIG_KEYS, validate_config
from tabarena.models.tabm._internal.embeddings import NUM_EMB_TYPES
from tabarena.models.tabm._internal.optim import OPTIMIZERS
from tabarena.models.tabm._internal.schedules import HORIZON_SCHEDULES, LR_SCHEDULES
from tabarena.models.tabm.study import PRODUCTION_RECIPE, STUDY_BASE_CONFIG, TABM_STUDIES

STUDY_NAMES = sorted(TABM_STUDIES)


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_every_arm_config_is_a_valid_tabm_config(study_name: str) -> None:
    """A typo in an arm's overrides would otherwise benchmark the default config."""
    study = TABM_STUDIES[study_name]
    for arm in study.arms:
        for config in study.config_generator(arm).generate_all_configs_lst(num_random_configs=3):
            validate_config({k: v for k, v in config.items() if k not in ("ag_args", "ag_args_ensemble")})


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_every_arm_names_a_real_optimizer_and_schedule(study_name: str) -> None:
    study = TABM_STUDIES[study_name]
    for arm in study.arms:
        config = study.arm_config(arm)
        assert config.get("optimizer", "adamw") in OPTIMIZERS
        assert config.get("lr_schedule", "constant") in LR_SCHEDULES


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_horizon_schedules_get_a_finite_epoch_budget(study_name: str) -> None:
    """A decay schedule under an unbounded budget is indistinguishable from a constant LR."""
    study = TABM_STUDIES[study_name]
    for arm in study.arms:
        config = study.arm_config(arm)
        if config.get("lr_schedule") in HORIZON_SCHEDULES:
            assert config["n_epochs"] == STUDY_BASE_CONFIG["n_epochs"]


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_plateau_can_fire_before_early_stopping_does(study_name: str) -> None:
    """``plateau`` reduces the LR only if its patience is shorter than the loop's."""
    study = TABM_STUDIES[study_name]
    for arm in study.arms:
        config = study.arm_config(arm)
        if config.get("lr_schedule") == "plateau":
            assert config["plateau_patience"] < config["patience"]


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_each_study_has_a_production_baseline(study_name: str) -> None:
    """Without it a study compares its arms only to each other, never to what it must beat."""
    study = TABM_STUDIES[study_name]
    by_name = {arm.name: arm for arm in study.arms}
    assert "baseline" in by_name, "a study with no production baseline cannot show a win"
    baseline = study.arm_config(by_name["baseline"])
    assert baseline["patience"] == PRODUCTION_RECIPE["patience"]
    assert baseline["n_epochs"] == PRODUCTION_RECIPE["n_epochs"]
    # The baseline must not carry any of the recipe changes the studies exist to test.
    for changed in ("optimizer", "lr_schedule", "num_emb_type", "arch_type"):
        assert changed not in baseline


@pytest.mark.parametrize("study_name", STUDY_NAMES)
def test_a_study_that_changes_the_budget_also_prices_it(study_name: str) -> None:
    """A fixed budget is itself a change, so those studies need ``control`` as well.

    ``control`` is the production recipe under the study's budget, so arms read against it
    isolate the arm's change, and ``baseline`` versus ``control`` prices the budget alone.
    """
    study = TABM_STUDIES[study_name]
    by_name = {arm.name: arm for arm in study.arms}
    # Only the epoch budget matters here. A study may pin other shared settings (the
    # embedding study pins depth) without needing a control arm for them, because those
    # pins are no-ops for the baseline rather than a different training protocol.
    budget = {key: study.base_config.get(key) for key in ("n_epochs", "patience")}
    if budget == dict(PRODUCTION_RECIPE):
        assert "control" not in by_name, "a study running the production budget needs no control arm"
        return
    assert "control" in by_name
    assert study.arm_config(by_name["control"]) == dict(study.base_config)


def test_the_lr_study_holds_the_optimizer_fixed() -> None:
    """The LR study must vary only the schedule, or its arms are not attributable."""
    for arm in TABM_STUDIES["lr"].arms:
        assert "optimizer" not in arm.overrides


def test_the_lr_study_covers_every_schedule() -> None:
    covered = {TABM_STUDIES["lr"].arm_config(arm).get("lr_schedule", "constant") for arm in TABM_STUDIES["lr"].arms}
    assert covered == set(LR_SCHEDULES)


def test_the_optimizer_study_covers_every_optimizer() -> None:
    covered = {TABM_STUDIES["optim"].arm_config(arm).get("optimizer", "adamw") for arm in TABM_STUDIES["optim"].arms}
    assert covered == set(OPTIMIZERS)


def test_muon_arms_sample_their_own_learning_rate() -> None:
    """Muon's LR is on a different scale from Adam's, so the shared ``lr`` cannot tune it."""
    study = TABM_STUDIES["optim"]
    for arm in study.arms:
        if study.arm_config(arm).get("optimizer") == "muon":
            configs = study.config_generator(arm).get_searcher_configs(3)
            assert all(0 < config["muon_lr"] < 1 for config in configs)


def test_the_embedding_study_covers_every_embedding_type() -> None:
    covered = {TABM_STUDIES["emb"].arm_config(arm).get("num_emb_type", "pwl") for arm in TABM_STUDIES["emb"].arms}
    assert covered == set(NUM_EMB_TYPES)


def test_the_embedding_study_pins_depth() -> None:
    """``TabM.make`` picks 2 blocks with embeddings and 3 without.

    Left on "auto", the ``none`` arm would be a deeper model than every other arm and the
    study would be measuring depth alongside embeddings.
    """
    study = TABM_STUDIES["emb"]
    depths = {study.arm_config(arm)["n_blocks"] for arm in study.arms}
    assert depths == {2}


def test_the_embedding_study_holds_the_optimizer_and_schedule_fixed() -> None:
    for arm in TABM_STUDIES["emb"].arms:
        assert "optimizer" not in arm.overrides
        assert "lr_schedule" not in arm.overrides


def test_periodic_arms_sample_their_frequency_scale() -> None:
    """The periodic family's most sensitive knob has no dimension in the shared space."""
    study = TABM_STUDIES["emb"]
    for arm in study.arms:
        if study.arm_config(arm).get("num_emb_type", "").startswith("periodic"):
            configs = study.config_generator(arm).get_searcher_configs(3)
            assert all(config["num_emb_frequency_init_scale"] > 0 for config in configs)


def test_the_arch_study_covers_every_architecture() -> None:
    covered = {TABM_STUDIES["arch"].arm_config(arm).get("arch_type", "tabm-mini") for arm in TABM_STUDIES["arch"].arms}
    assert covered == {"tabm-mini", "tabm", "tabm-packed"}


def test_the_search_space_study_refuses_to_run_untuned() -> None:
    """Its arms are identical at their default config, so an untuned run compares nothing."""
    study = TABM_STUDIES["space"]
    assert study.min_configs > 0
    with pytest.raises(ValueError, match="needs n_configs"):
        study.build_models(n_configs=0)
    assert len(study.build_models(n_configs=study.min_configs)) == len(study.arms)


def test_the_expanded_arm_widens_exactly_the_intended_ranges() -> None:
    """The widened dimensions must reach values the current space cannot produce."""
    study = TABM_STUDIES["space"]
    by_name = {arm.name: arm for arm in study.arms}
    baseline = study.config_generator(by_name["baseline"]).get_searcher_configs(200)
    expanded = study.config_generator(by_name["expanded"]).get_searcher_configs(200)

    assert min(c["n_blocks"] for c in baseline) == 2
    assert min(c["n_blocks"] for c in expanded) == 1
    assert min(c["d_block"] for c in baseline) >= 128
    assert min(c["d_block"] for c in expanded) < 128
    assert max(c["lr"] for c in baseline) <= 3e-3
    assert max(c["lr"] for c in expanded) > 3e-3
    # Everything else stays paired, so the comparison isolates the widened ranges.
    for base_config, wide_config in zip(baseline, expanded, strict=True):
        for key in ("weight_decay", "dropout", "d_embedding", "num_emb_n_bins", "tabm_k"):
            assert base_config[key] == wide_config[key]


def test_the_capacity_study_brackets_the_default_ensemble_size() -> None:
    """``tabm_k`` is pinned at 32 everywhere, so the study has to look both ways from it."""
    study = TABM_STUDIES["capacity"]
    sizes = sorted(study.arm_config(arm).get("tabm_k", 32) for arm in study.arms)
    assert min(sizes) == 1, "a k=1 arm is what prices the ensemble against a single MLP"
    assert 32 in sizes
    assert max(sizes) > 32, "without a larger arm the study cannot say 32 is enough"


def test_the_capacity_study_varies_only_the_ensemble_size() -> None:
    for arm in TABM_STUDIES["capacity"].arms:
        assert set(arm.overrides) <= {"tabm_k"}


def test_the_recipe_study_changes_one_thing_per_arm() -> None:
    """A one-factor-at-a-time screen: an arm changing two settings is not attributable."""
    for arm in TABM_STUDIES["recipe"].arms:
        assert len(arm.overrides) <= 1, f"{arm.name} changes {sorted(arm.overrides)}"


def test_the_recipe_study_covers_the_pinned_constants() -> None:
    """These are the settings every one of the 200 search-space configs pins to one value."""
    changed = {key for arm in TABM_STUDIES["recipe"].arms for key in arm.overrides}
    assert changed == {"share_training_batches", "gradient_clipping_norm", "average_logits", "betas"}


def test_the_recipe_study_betas_arms_hold_beta1_fixed() -> None:
    """Only the second-moment decay is under test; moving beta1 too would confound it."""
    betas = [arm.overrides["betas"] for arm in TABM_STUDIES["recipe"].arms if "betas" in arm.overrides]
    assert len(betas) >= 2
    assert len({beta1 for beta1, _ in betas}) == 1
    assert len({beta2 for _, beta2 in betas}) == len(betas)


def test_the_throughput_study_varies_only_the_prediction_batch() -> None:
    """Its arms must be the same model, or they measure accuracy instead of time."""
    study = TABM_STUDIES["throughput"]
    for arm in study.arms:
        assert set(arm.overrides) <= {"eval_batch_size_multiplier"}
    multipliers = sorted(study.arm_config(arm).get("eval_batch_size_multiplier", 1.0) for arm in study.arms)
    assert multipliers[0] == 1.0
    assert len(set(multipliers)) == len(multipliers)


def test_study_arm_names_are_stable() -> None:
    """Arm names are baked into result paths, so a rename orphans an existing run's results."""
    assert [arm.name for arm in TABM_STUDIES["lr"].arms] == [
        "baseline",
        "control",
        "warmup",
        "cosine",
        "linear",
        "wsd",
        "plateau",
    ]


def test_known_config_keys_cover_the_new_hyperparameters() -> None:
    assert {"optimizer", "lr_schedule", "muon_lr", "muon_scope", "lr_warmup_frac"} <= KNOWN_CONFIG_KEYS
