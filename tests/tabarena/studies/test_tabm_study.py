from __future__ import annotations

import pytest

from tabarena.models.tabm._internal._tabm_internal import KNOWN_CONFIG_KEYS, validate_config
from tabarena.models.tabm._internal.optim import OPTIMIZERS
from tabarena.models.tabm._internal.schedules import HORIZON_SCHEDULES, LR_SCHEDULES
from tabarena.models.tabm.study import STUDY_BASE_CONFIG, TABM_STUDIES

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
def test_each_study_carries_both_reference_arms(study_name: str) -> None:
    """Arms are read against ``control``; ``baseline`` prices the fixed budget itself."""
    study = TABM_STUDIES[study_name]
    by_name = {arm.name: arm for arm in study.arms}
    assert "baseline" in by_name, "a study with no production baseline cannot show a win"
    assert "control" in by_name
    assert study.arm_config(by_name["control"]) == dict(STUDY_BASE_CONFIG)
    assert study.arm_config(by_name["baseline"])["patience"] == 16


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
