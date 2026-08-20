from __future__ import annotations

import pickle
import sys

import pytest
from autogluon.core.models import AbstractModel

from tabarena.studies import Arm, Study


class _DummyModel(AbstractModel):
    ag_key = "DUMMY"
    ag_name = "Dummy"


def _sampler(num_configs: int) -> list[dict]:
    """A deterministic stand-in for a model's random search space."""
    return [{"lr": 0.1 * (index + 1), "d_block": 64} for index in range(num_configs)]


def _study(**kwargs) -> Study:
    defaults = {
        "name": "demo",
        "model_cls": _DummyModel,
        "module": __name__,
        "search_space_func": _sampler,
        "arms": (
            Arm(name="control", description="baseline"),
            Arm(name="cosine", overrides={"lr_schedule": "warmup_cosine"}),
        ),
    }
    return Study(**{**defaults, **kwargs})


def test_each_arm_gets_its_own_model_class_and_names() -> None:
    """Arms must not share an ``ag_name``: TabArena pools same-named configs into one method."""
    study = _study()
    classes = [study.arm_model_cls(arm) for arm in study.arms]
    assert len({cls.ag_name for cls in classes}) == len(classes)
    assert len({cls.ag_key for cls in classes}) == len(classes)
    assert all(issubclass(cls, _DummyModel) for cls in classes)
    assert classes[0].ag_name == "Dummy-demo-control"
    assert classes[0].ag_key == "DUMMY-DEMO-CONTROL"


def test_arm_model_class_is_cached() -> None:
    study = _study()
    assert study.arm_model_cls(study.arms[0]) is study.arm_model_cls(study.arms[0])


def test_arm_model_class_pickles_by_reference() -> None:
    """Ray workers unpickle the class by import, so it must resolve from its module."""
    study = _study()
    arm_cls = study.arm_model_cls(study.arms[0])
    assert pickle.loads(pickle.dumps(arm_cls)) is arm_cls


def test_arm_model_class_survives_its_module_leaving_sys_modules() -> None:
    """Reading the module out of ``sys.modules`` would break after a purge or reload.

    ``tests/tabarena/models/test_lazy_imports.py`` deletes ``tabarena.*`` entries to
    observe fresh imports, which is enough to trip a ``sys.modules[...]`` lookup.
    """
    study = _study()
    removed = sys.modules.pop(__name__)
    try:
        arm_cls = study.arm_model_cls(study.arms[0])
    finally:
        sys.modules[__name__] = removed
    assert arm_cls.ag_name == "Dummy-demo-control"


def test_overrides_win_over_base_and_sampled_config() -> None:
    """An arm's identity must survive both the base config and the search space."""
    study = _study(
        base_config={"n_epochs": 100, "lr": 0.5},
        arms=(Arm(name="pinned", overrides={"lr": 0.002, "n_epochs": 7}),),
    )
    arm = study.arms[0]
    assert study.arm_config(arm) == {"n_epochs": 7, "lr": 0.002}
    sampled = study.config_generator(arm).get_searcher_configs(1)[0]
    assert sampled["lr"] == 0.002
    assert sampled["n_epochs"] == 7
    assert sampled["d_block"] == 64  # the sampled value survives where the arm is silent


def test_arms_draw_identical_shared_configs() -> None:
    """The comparison is paired: arms differ by their overrides, not by their draws."""
    study = _study()
    per_arm = [study.config_generator(arm).get_searcher_configs(4) for arm in study.arms]
    for control_config, arm_config in zip(per_arm[0], per_arm[1], strict=True):
        assert control_config["lr"] == arm_config["lr"]
        assert control_config["d_block"] == arm_config["d_block"]


def test_arm_search_space_adds_arm_only_hyperparameters() -> None:
    study = _study(
        arms=(
            Arm(name="control"),
            Arm(name="muon", overrides={"optimizer": "muon"}, search_space_func=lambda n: [{"muon_lr": 0.02}] * n),
        ),
    )
    control, muon = (study.config_generator(arm).get_searcher_configs(2) for arm in study.arms)
    assert all("muon_lr" not in config for config in control)
    assert all(config["muon_lr"] == 0.02 for config in muon)


def test_build_models_pairs_each_arm_with_the_config_count() -> None:
    study = _study()
    models = study.build_models(n_configs=3)
    assert [count for _, count in models] == [3, 3]
    assert [gen.name for gen, _ in models] == ["Dummy-demo-control", "Dummy-demo-cosine"]


def test_default_config_is_always_present() -> None:
    """``n_configs=0`` must still run each arm's own default config."""
    study = _study()
    configs = study.config_generator(study.arms[0]).generate_all_configs(num_random_configs=0)
    assert list(configs) == ["Dummy-demo-control_c1"]


def test_eval_methods_override_the_registry_lookup() -> None:
    """Arms are not registered models, so the AG name cannot be resolved from the registry."""
    study = _study()
    methods = study.eval_methods()
    assert [method.name for method in methods] == ["Dummy-demo-control", "Dummy-demo-cosine"]
    assert all(method.ag_name_override == method.name for method in methods)
    assert [method.ag_name for method in methods] == [method.name for method in methods]


def test_requesting_random_configs_without_a_search_space_is_rejected() -> None:
    study = _study(search_space_func=None)
    with pytest.raises(ValueError, match="has a search_space_func"):
        study.config_generator(study.arms[0]).get_searcher_configs(2)


def test_duplicate_arm_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate arm names"):
        _study(arms=(Arm(name="a"), Arm(name="a")))


def test_a_study_needs_at_least_one_arm() -> None:
    with pytest.raises(ValueError, match="no arms"):
        _study(arms=())


@pytest.mark.parametrize("name", ["with_underscore", "with space", "with.dot", "", "-leading"])
def test_invalid_arm_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="hyphen-separated alphanumerics"):
        Arm(name=name)


def test_summary_lists_every_arm() -> None:
    summary = _study().summary()
    assert "control" in summary
    assert "cosine" in summary
    assert "warmup_cosine" in summary
