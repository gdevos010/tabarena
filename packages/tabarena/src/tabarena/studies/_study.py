"""Benchmark training-recipe variants of one model as separately scored methods.

A *study* is a set of *arms*: hyperparameter variants of a single model that are meant
to be run side by side and read as one comparison, such as "which learning-rate schedule
is best for TabM". Every arm is a normal TabArena method, so a study needs no evaluation
machinery of its own: it produces one leaderboard row per arm through the ordinary run
and eval path.

Two properties make the resulting numbers comparable.

**Each arm is its own method.** TabArena names an experiment after the model class's
``ag_name``, and pools every config sharing that name into one method's HPO pool. Arms
that shared a class would therefore be tuned against each other rather than compared, so
:class:`Study` gives each arm a generated subclass with its own ``ag_key`` / ``ag_name``
(the same shape as a hand-written variant such as ``Nori30MModel``, generated because a
study's arm list changes as the study evolves).

**Arms are paired.** Every arm samples the same random configurations from the study's
search space and layers its own overrides on top, so a difference between two arms comes
from the overrides rather than from having drawn different hyperparameters. This requires
``search_space_func`` to be deterministic; TabArena's ``generate_configs_*`` functions are
(they take a fixed seed).

Arms are not registered in the model registry: they are experiments, not leaderboard
entrants, and would otherwise show up on the public leaderboard. Pass
:meth:`Study.eval_methods` to the eval config, which supplies the ``ag_name_override``
that a registry lookup would otherwise fail to resolve.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tabarena.utils.config_utils import CustomAGConfigGenerator

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from autogluon.core.models import AbstractModel

    from tabarena.evaluation import EvalMethod

#: Arm names go into AutoGluon model names, config names, and result folder names, so
#: they are restricted to hyphen-separated alphanumerics.
_ARM_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


@dataclass(frozen=True)
class Arm:
    """One variant in a study.

    Attributes:
        name: short identifier, unique within the study. It becomes part of the arm's
            AutoGluon name and of every result path, so it is restricted to
            hyphen-separated alphanumerics.
        overrides: hyperparameters layered on top of the study's base config and on top
            of each sampled random config. These win over both, which is what pins the
            arm's identity: an arm that fixes ``optimizer`` keeps that optimizer for
            every one of its configs.
        search_space_func: optional sampler for hyperparameters that only this arm has,
            called with the number of configs. Needed when an arm introduces a knob the
            study's shared search space knows nothing about, such as Muon's own learning
            rate, which lives on a different scale from Adam's and so cannot be tuned by
            the shared ``lr`` dimension. Sampled under :attr:`overrides`, which still win.
        description: what this arm tests, for the study summary.
    """

    name: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    search_space_func: Callable[[int], list[dict]] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not _ARM_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"Arm name {self.name!r} must be hyphen-separated alphanumerics; it is used in "
                "AutoGluon model names, config names, and result folder names."
            )


@dataclass(frozen=True)
class Study:
    """A set of arms benchmarked against each other.

    Attributes:
        name: the study's identifier, used in each arm's AutoGluon name.
        model_cls: the model class every arm subclasses.
        arms: the variants to compare. Include an arm that reproduces the model's
            current default recipe: without it the study measures the arms against each
            other but not against the baseline it is trying to beat.
        module: the ``__name__`` of the module defining the study. The generated arm
            classes are attached to it so they can be imported by reference, which is
            what lets Ray workers unpickle them in a distributed run.
        base_config: hyperparameters shared by every arm, applied under the arm's own
            overrides. Use it for the settings that hold the study's protocol fixed
            (for example a fixed epoch budget).
        search_space_func: the model's random search-space sampler, called with the
            number of configs. Must be deterministic, so that all arms draw the same
            configurations.
        min_configs: the smallest ``n_configs`` :meth:`build_models` will accept. Defaults
            to 0, since most studies are answerable from each arm's default config. Set it
            for a study whose arms differ only in what they *sample*: those arms are
            identical at their default config, so launching such a study untuned would
            spend a full benchmark run on copies of the same model.
    """

    name: str
    model_cls: type[AbstractModel]
    arms: tuple[Arm, ...]
    module: str
    base_config: Mapping[str, Any] = field(default_factory=dict)
    search_space_func: Callable[[int], list[dict]] | None = None
    min_configs: int = 0

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError(f"Study {self.name!r} has no arms.")
        names = [arm.name for arm in self.arms]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Study {self.name!r} has duplicate arm names: {duplicates}.")
        if not _ARM_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"Study name {self.name!r} must be hyphen-separated alphanumerics.")

    def arm_model_cls(self, arm: Arm) -> type[AbstractModel]:
        """The generated model class for ``arm``, created once and cached on the module.

        The class carries the arm's own ``ag_key`` / ``ag_name`` so TabArena treats the
        arm as a distinct method. It is attached to :attr:`module` under its class name,
        which makes it importable by reference and therefore picklable.

        The module is resolved through ``importlib`` rather than read out of
        ``sys.modules``, so the class is always attached to the module object that
        ``sys.modules`` currently holds. That is the object pickle will consult when
        resolving the class by reference, and it is not necessarily the one this study
        was defined in (anything that reloads or purges the module replaces it).
        """
        class_name = f"{self.model_cls.__name__}_{self.name}_{arm.name}".replace("-", "_")
        module = importlib.import_module(self.module)
        existing = getattr(module, class_name, None)
        if existing is not None:
            return existing

        arm_cls = type(
            class_name,
            (self.model_cls,),
            {
                "ag_key": f"{self.model_cls.ag_key}-{self.name}-{arm.name}".upper(),
                "ag_name": self.arm_ag_name(arm),
                "__module__": self.module,
                "__doc__": (
                    f"Study arm {arm.name!r} of {self.name!r}: {arm.description or 'no description'}.\n\n"
                    f"Generated by tabarena.studies; see {self.module} for the arm's overrides."
                ),
            },
        )
        arm_cls.__qualname__ = class_name
        setattr(module, class_name, arm_cls)
        return arm_cls

    def arm_ag_name(self, arm: Arm) -> str:
        """The arm's AutoGluon name, which is also its leaderboard method name."""
        return f"{self.model_cls.ag_name}-{self.name}-{arm.name}"

    def arm_config(self, arm: Arm, sampled: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """One config for ``arm``: the base config, then ``sampled``, then the overrides."""
        return {**self.base_config, **(sampled or {}), **arm.overrides}

    def config_generator(self, arm: Arm) -> CustomAGConfigGenerator:
        """The config generator for ``arm``: its default config plus its share of the search space.

        The shared search space is sampled identically for every arm (pairing the
        comparison), then the arm's own sampler adds any knobs only it has, then the
        arm's overrides are applied last.
        """

        def search_space_func(num_configs: int) -> list[dict]:
            if self.search_space_func is None and arm.search_space_func is None:
                raise ValueError(
                    f"Study {self.name!r} was asked for {num_configs} random configs, but neither it "
                    f"nor arm {arm.name!r} has a search_space_func."
                )
            shared = self.search_space_func(num_configs) if self.search_space_func else [{}] * num_configs
            arm_specific = arm.search_space_func(num_configs) if arm.search_space_func else [{}] * num_configs
            return [
                self.arm_config(arm, {**sampled, **extra}) for sampled, extra in zip(shared, arm_specific, strict=True)
            ]

        return CustomAGConfigGenerator(
            model_cls=self.arm_model_cls(arm),
            search_space_func=search_space_func,
            name=self.arm_ag_name(arm),
            manual_configs=[self.arm_config(arm)],
        )

    def build_models(self, n_configs: int = 0) -> list[tuple[CustomAGConfigGenerator, int]]:
        """The ``models`` entries to hand to an experiment bundle or a ``ModelJob``.

        Args:
            n_configs: random configs per arm, on top of each arm's default config.
                ``0`` runs the default config only, which is the cheapest way to compare
                recipes; a positive value additionally compares them under tuning. Must be
                at least :attr:`min_configs`.

        Raises:
            ValueError: if ``n_configs`` is below :attr:`min_configs`, which would launch
                a run whose arms cannot differ.
        """
        if n_configs < self.min_configs:
            raise ValueError(
                f"Study {self.name!r} needs n_configs >= {self.min_configs} to be meaningful "
                f"(its arms differ in what they sample, not in their default config), got {n_configs}."
            )
        return [(self.config_generator(arm), n_configs) for arm in self.arms]

    def eval_methods(self) -> list[EvalMethod]:
        """One ``EvalMethod`` per arm, with the ``ag_name_override`` arms need.

        Arms are deliberately absent from the model registry, so the registry lookup that
        normally resolves a method's AutoGluon name has nothing to find.
        """
        from tabarena.evaluation import EvalMethod

        return [EvalMethod(name=self.arm_ag_name(arm), ag_name_override=self.arm_ag_name(arm)) for arm in self.arms]

    def summary(self) -> str:
        """A table of the study's arms and what each one changes."""
        width = max(len(arm.name) for arm in self.arms)
        lines = [f"Study {self.name!r} ({len(self.arms)} arms on {self.model_cls.ag_name})"]
        if self.base_config:
            lines.append(f"  base config: {dict(self.base_config)}")
        if self.min_configs:
            lines.append(f"  requires n_configs >= {self.min_configs} (its arms differ only in what they sample)")
        lines.extend(
            f"  {arm.name:<{width}}  {arm.description or '-'}\n  {'':<{width}}  {self._arm_delta(arm)}"
            for arm in self.arms
        )
        return "\n".join(lines)

    def _arm_delta(self, arm: Arm) -> str:
        """How ``arm`` differs from the study's base config, for :meth:`summary`."""
        parts = []
        if arm.overrides:
            parts.append(f"overrides: {dict(arm.overrides)}")
        if arm.search_space_func is not None:
            parts.append(f"samples its own: {arm.search_space_func.__name__}")
        return "; ".join(parts) if parts else "(no change: this is the reference arm)"
