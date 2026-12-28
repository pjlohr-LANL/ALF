"""The coordinator's side of adaptive builder choices: how often each arm's structures yield frames to label.

For a task that declares ``builder_arms``, such as
:func:`alframework.builders.adaptive_builder.adaptive_builder_task`, the coordinator tracks two counts per
arm or per level of each factor.

- **trials**: structures whose sampling came back, except those whose sampler task failed;
- **labels**: frames selected for QM, whether a trajectory's first uncertain frame or a cohort's selection.

A structure built from several factors' levels counts for each of them. Arm *i* (or a factor's level *i*) with
weight *w_i* is then drawn with probability::

    r_i = (labels_i + 1) / (trials_i + 1)
    p_i = (1 - exploration) * w_i r_i / sum_j w_j r_j + exploration * w_i / sum_j w_j

The sums run over the arms, or over that factor's levels. An arm whose structures yield more labels is built
more often, and every arm keeps at least ``exploration`` of its configured share. When a new model is promoted, every
count is multiplied by ``memory``: outcomes under an older model say less about the new one. The counts and
probabilities live in the status file, as ``builder_arm_counts`` (``{arm: [labels, trials]}``, or
``{factor: {level: [labels, trials]}}``) and ``builder_arm_probabilities`` (``{arm: p}``, or
``{factor: {level: p}}``), so a restart carries on from them, and builder tasks read the probabilities from there.
"""

import math

from alframework.builders.adaptive_builder import (
    ARMS, BUILDER_ARMS, adaptation_settings, base_probabilities, check_frame_handoff, factor_settings,
)
from alframework.tools.capabilities import declared
from alframework.tools.molecules import MoleculesObject

#: Accepted frame and trial counts in the run status.
COUNTS = 'builder_arm_counts'
#: Draw probabilities passed from the run status to builder tasks.
PROBABILITIES = 'builder_arm_probabilities'


def arm_probabilities(arms, counts, exploration):
    """Each arm's probability from its weight and ``[labels, trials]`` counts (see the module description)."""
    weights = base_probabilities(arms)
    rates = {name: (counts[name][0] + 1.0) / (counts[name][1] + 1.0) for name in arms}
    scored = sum(weights[name] * rates[name] for name in arms)
    return {name: (1 - exploration) * weights[name] * rates[name] / scored + exploration * weights[name]
            for name in arms}


def _pair(value):
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(count, (int, float)) and not isinstance(count, bool)
                    and math.isfinite(count) and count >= 0 for count in value)):
        return [float(value[0]), float(value[1])]
    return None


def _held_counts(counts, arms):
    """``{factor: {level: [labels, trials]}}`` from counts as the status holds them; entries of the other shape,
    from before an edit between arms and factors, are dropped."""
    counts = counts if isinstance(counts, dict) else {}
    counts = {ARMS: counts} if arms else counts
    return {str(factor): {str(level): pair for level, value in levels.items() if (pair := _pair(value)) is not None}
            for factor, levels in counts.items() if isinstance(levels, dict)}


class BuilderArms:
    """Counts and probabilities of a run's builder arms, or of each factor's levels."""

    def __init__(self, counts=None):
        # {factor: {level: [labels, trials]}}; an arms configuration's one factor is ARMS.
        self.levels = {}
        self.chances = {}
        self.memory = None
        self._model = None
        self._held = counts
        self._pending = {}

    @property
    def counts(self):
        """The counts as the status holds them."""
        return self._as_held({factor: {level: list(pair) for level, pair in levels.items()}
                              for factor, levels in self.levels.items()})

    @property
    def probabilities(self):
        """The probabilities as the status holds them."""
        return self._as_held({factor: dict(levels) for factor, levels in self.chances.items()})

    def _as_held(self, nested):
        return nested.get(ARMS, {}) if set(nested) == {ARMS} else nested

    @classmethod
    def for_run(cls, builder_task, builder_config, status, master_config=None):
        """The run's arms, restored from ``status``, or ``None`` for a builder that doesn't declare ``builder_arms``."""
        if BUILDER_ARMS not in declared(builder_task):
            return None
        check_frame_handoff(master_config)
        arms = cls(status.get(COUNTS))
        arms.update(status, builder_config)
        return arms

    def _credit(self, arm, index):
        drawn = {ARMS: arm} if isinstance(arm, str) else arm
        if not isinstance(drawn, dict):
            return
        for factor, level in drawn.items():
            if isinstance(level, str) and level in self.levels.get(factor, {}):
                self.levels[factor][level][index] += 1

    def observe(self, sampler_results, labeled_frames, cohort_status=None):
        """Credit each cohort's trials and selections together when it closes.

        A new model can be promoted before the last trajectory finishes. Keep only the arm names of pending
        trials so that a promotion never discounts the denominator before the numerator arrives.
        """
        pending = {entry['cohort_id'] for entry in cohort_status['open']} if cohort_status is not None else set()
        for result in sampler_results:
            metadata = result.get_metadata() if isinstance(result, MoleculesObject) else {}
            if metadata.get('trajectory_outcome') == 'failed':
                continue
            cohort = metadata.get('cohort_id')
            if cohort in pending:
                self._pending.setdefault(cohort, []).append(metadata.get('builder_arm'))
            else:
                self._credit(metadata.get('builder_arm'), 1)
        for cohort in self._pending.keys() - pending:
            for arm in self._pending.pop(cohort):
                self._credit(arm, 1)
        for frame in labeled_frames:
            if isinstance(frame, MoleculesObject):
                self._credit(frame.get_metadata().get('builder_arm'), 0)

    def new_generation(self):
        """A new model was promoted: older outcomes count ``memory`` as much."""
        for levels in self.levels.values():
            for pair in levels.values():
                pair[0] *= self.memory
                pair[1] *= self.memory

    def update(self, status, builder_config):
        """Read the arms or factors from the current builder configuration and write counts and probabilities to
        ``status``.

        An arm, factor or level added by an edit starts with no counts; a removed one is dropped.
        """
        factors = factor_settings(builder_config)
        adaptation = adaptation_settings(builder_config)
        self.memory = adaptation['memory']
        model = status.get('current_model_id')
        if self._model is not None and self._model != model:
            self.new_generation()
        self._model = model
        if self._held is not None:
            self.levels, self._held = _held_counts(self._held, ARMS in factors), None
        self.levels = {factor: {level: self.levels.get(factor, {}).get(level, [0.0, 0.0]) for level in levels}
                       for factor, levels in factors.items()}
        self.chances = {factor: arm_probabilities(levels, self.levels[factor], adaptation['exploration'])
                        for factor, levels in factors.items()}
        status[COUNTS] = self.counts
        status[PROBABILITIES] = self.probabilities

    def describe(self):
        """One line: each arm's (or level's) probability, and its labels and trials, older generations counting
        less."""
        parts = []
        for factor in sorted(self.levels):
            arms = ', '.join(f'{level} {self.chances.get(factor, {}).get(level, 0):.2f} ({pair[0]:g}/{pair[1]:g})'
                             for level, pair in sorted(self.levels[factor].items()))
            parts.append(arms if factor == ARMS else f'{factor}: {arms}')
        return '; '.join(parts)
