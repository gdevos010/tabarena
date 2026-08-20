"""Benchmark training-recipe variants of one model as separately scored methods.

See :mod:`tabarena.studies._study` for what a study is and why arms are separate
methods, and :mod:`tabarena.models.tabm.study` for a worked example.
"""

from __future__ import annotations

from tabarena.studies._study import Arm, Study

__all__ = ["Arm", "Study"]
