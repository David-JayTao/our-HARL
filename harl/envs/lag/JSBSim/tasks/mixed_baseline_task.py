"""Opponent-diversity variant: mix scripted baselines across episodes.

This is an INNOVATION experiment, not part of the paper reproduction path.
It subclasses the official vs-baseline task classes and swaps the scripted
baseline agent at every episode reset according to a configured pool.

Semantics that stay fixed: observation/action spaces, rewards, termination,
hierarchy, and the evaluation protocol. Only the training-time opponent
distribution changes. To evaluate fairly, load the trained policy with the
standard fixed-baseline tasks (one evaluation per baseline type).
"""
import numpy as np

from .multiplecombat_vs_baseline_task import (
    MultipleCombatVsBaselineTask,
    HierarchicalMultipleCombatVsBaselineTask,
    HierarchicalMultipleCombatShootVsBaselineTask,
)


class MixedBaselineMixin:
    """Select a baseline agent from ``config.baseline_pool`` per episode."""

    def _init_baseline_pool(self):
        pool = getattr(self.config, "baseline_pool", None)
        if pool is None:
            pool = [self.config.baseline_type]
        if isinstance(pool, str):
            pool = [pool]
        self.baseline_pool = list(pool)
        self.current_baseline_type = self.baseline_pool[0]
        self.episode_baseline_types = []

    def _select_baseline(self, env):
        if len(self.baseline_pool) == 1:
            baseline_type = self.baseline_pool[0]
        else:
            # Use the environment RNG so worker seeds control the sequence.
            rng = getattr(env, "np_random", None)
            if rng is not None and hasattr(rng, "integers"):
                idx = int(rng.integers(len(self.baseline_pool)))
            elif rng is not None and hasattr(rng, "randint"):
                idx = int(rng.randint(len(self.baseline_pool)))
            else:
                idx = int(np.random.randint(len(self.baseline_pool)))
            baseline_type = self.baseline_pool[idx]
        self.baseline_type = baseline_type
        self.baseline_agent = self.load_agent(baseline_type)
        self.current_baseline_type = baseline_type
        self.episode_baseline_types.append(baseline_type)

    def reset(self, env):
        self._select_baseline(env)
        return super().reset(env)


class MixedMultipleCombatVsBaselineTask(
    MixedBaselineMixin, MultipleCombatVsBaselineTask
):
    def __init__(self, config):
        super().__init__(config)
        self._init_baseline_pool()


class MixedHierarchicalMultipleCombatVsBaselineTask(
    MixedBaselineMixin, HierarchicalMultipleCombatVsBaselineTask
):
    def __init__(self, config):
        super().__init__(config)
        self._init_baseline_pool()


class MixedHierarchicalMultipleCombatShootVsBaselineTask(
    MixedBaselineMixin, HierarchicalMultipleCombatShootVsBaselineTask
):
    def __init__(self, config):
        super().__init__(config)
        self._init_baseline_pool()
