"""The coordinator's side of adaptive builder choices: how often each recipe's structures yield frames to label.

For a task that declares ``adaptive_recipes``, such as
:func:`alframework.builders.adaptive_builder.adaptive_builder_task`, the coordinator tracks two counts per
recipe or per level of each factor.

- **trials**: structures drawn for it whose outcome is known: their trajectory came back, however it ended, or their
  builder or sampler task failed;
- **labels**: frames selected for QM, whether a trajectory's first uncertain frame or a cohort's selection.

Failures count because a recipe that fails gives no labels for its draws: left out, it would keep the rate of a recipe
never tried and be drawn more often than the recipes that work. A task lost with its worker or allocation says nothing
about its recipes and isn't counted. Neither is the bootstrap, whose draws keep the starting shares so that a
restarted finite bootstrap builds the same structures.

A structure built from several factors' levels counts for each of them. With *s_i* the fraction of the configured
``share`` values that recipe *i* (or a factor's level *i*) holds, it is then drawn with probability::

    r_i = (labels_i + 1) / (trials_i + 1)
    p_i = adaptive_fraction * s_i r_i / sum_j s_j r_j + (1 - adaptive_fraction) * s_i

The sum runs over the recipes, or over that factor's levels. A recipe whose structures yield more labels is built
more often, and every recipe keeps at least ``1 - adaptive_fraction`` of its starting share. A recipe that starts from
sampled frames (:mod:`alframework.tools.revisit_frames`) has probability 0 while the current model has none to start
from, and the others share its draws. When a new model is promoted, every count is multiplied by ``adaptive_memory``:
outcomes under an older model say less about the new one.

The counts and probabilities live in the status file, as ``adaptive_recipe_counts`` (``{recipe: [labels, trials]}``, or
``{factor: {level: [labels, trials]}}``) and ``adaptive_recipe_probabilities`` (``{recipe: p}``, or
``{factor: {level: p}}``), so a restart carries on from them, and builder tasks read the probabilities from there.
"""

import math

from alframework.builders.adaptive_builder import (
    ADAPTIVE_RECIPES, RECIPES, adaptation_settings, check_frame_handoff, current_draw, factor_settings,
    recorded_recipe, revisiting_recipes, starting_shares,
)
from alframework.tools.builder_outputs import builder_outputs
from alframework.tools.capabilities import declared
from alframework.tools.molecules import MoleculesObject
from alframework.tools.parsl_tasks import lost_with_worker
from alframework.tools.revisit_frames import recent_rounds

#: Accepted frame and trial counts in the run status.
COUNTS = 'adaptive_recipe_counts'
#: Draw probabilities passed from the run status to builder tasks.
PROBABILITIES = 'adaptive_recipe_probabilities'


def recipe_probabilities(recipes, counts, adaptive_fraction, idle=()):
    """Each recipe's probability from its share and ``[labels, trials]`` counts (see the module description), 0 for the
    ``idle`` ones."""
    shares = starting_shares(recipes, idle)
    rates = {name: (counts[name][0] + 1.0) / (counts[name][1] + 1.0) for name in recipes}
    scored = sum(shares[name] * rates[name] for name in recipes)
    return {name: adaptive_fraction * shares[name] * rates[name] / scored + (1 - adaptive_fraction) * shares[name]
            for name in recipes}


def _pair(value):
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(count, (int, float)) and not isinstance(count, bool)
                    and math.isfinite(count) and count >= 0 for count in value)):
        return [float(value[0]), float(value[1])]
    return None


def _held_counts(counts, recipes):
    """``{factor: {level: [labels, trials]}}`` from counts as the status holds them; entries of the other shape,
    from before an edit between recipes and factors, are dropped."""
    counts = counts if isinstance(counts, dict) else {}
    counts = {RECIPES: counts} if recipes else counts
    return {str(factor): {str(level): pair for level, value in levels.items() if (pair := _pair(value)) is not None}
            for factor, levels in counts.items() if isinstance(levels, dict)}


class AdaptiveRecipes:
    """Counts and probabilities of a run's builder recipes, or of each factor's levels."""

    def __init__(self, counts=None):
        # {factor: {level: [labels, trials]}}; a recipes configuration's one factor is RECIPES.
        self.levels = {}
        self.chances = {}
        self.memory = None
        self._model = None
        self._held = counts
        self._pending = {}
        self._builds = {}  # builder task -> the IDs, configuration and probabilities it was given
        self._reported = set()  # recipes already reported as failing to build in this process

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
        return nested.get(RECIPES, {}) if set(nested) == {RECIPES} else nested

    @classmethod
    def for_run(cls, builder_task, builder_config, status, master_config=None, revisit_frames=None):
        """The run's recipes, restored from ``status``, or ``None`` for a builder that doesn't declare
        ``adaptive_recipes``. ``revisit_frames`` is as for :meth:`update`."""
        if ADAPTIVE_RECIPES not in declared(builder_task):
            return None
        check_frame_handoff(master_config)
        recipes = cls(status.get(COUNTS))
        recipes.update(status, builder_config, revisit_frames)
        return recipes

    def _credit(self, recipe, index):
        drawn = {RECIPES: recipe} if isinstance(recipe, str) else recipe
        if not isinstance(drawn, dict):
            return
        for factor, level in drawn.items():
            if isinstance(level, str) and level in self.levels.get(factor, {}):
                self.levels[factor][level][index] += 1

    def submitted(self, task, moleculeids, builder_config):
        """Keep what a builder ``task`` draws from, to tell the recipes of the structures it doesn't build."""
        self._builds[task] = (list(moleculeids), builder_config, self.probabilities)

    def finish_builds(self, queue, results, count=True):
        """Count the structures that the builder tasks just harvested from ``queue`` didn't build as trials, unless
        ``count`` is false.

        ``results`` are the harvested outputs. Returns how many structures are missing from the tasks that returned,
        and reports the first of them for each recipe: ``queue`` already logs and counts the tasks that failed.
        """
        built = {structure.get_moleculeid() for result in results
                 for structure in builder_outputs(result, 'adaptive_builder_task')}
        waiting = {id(task) for task in queue.task_list}
        failed = {id(task): lost_with_worker(task) for task in queue.last_failed}
        unbuilt = 0
        for task in [task for task in self._builds if id(task) not in waiting]:
            moleculeids, builder_config, probabilities = self._builds.pop(task)
            missing = [moleculeid for moleculeid in moleculeids if moleculeid not in built]
            if not missing or failed.get(id(task), False):
                continue
            draw = current_draw(builder_config, probabilities)
            for moleculeid in missing:
                recipe = recorded_recipe(draw(moleculeid)[0])
                if count:
                    self._credit(recipe, 1)
                if id(task) not in failed:
                    unbuilt += 1
                    self._report_unbuilt(moleculeid, recipe)
        return unbuilt

    def _report_unbuilt(self, moleculeid, recipe):
        if repr(recipe) not in self._reported:
            self._reported.add(repr(recipe))
            print(f'The adaptive builder built nothing for {moleculeid}, which drew {recipe!r}. The builder '
                  "worker's log gives any error. Later failures of this choice only lower its probability.", flush=True)

    def observe(self, sampler_results, labeled_frames, cohort_status=None, failed=()):
        """Credit each cohort's trials and selections together when it closes.

        ``failed`` are the structures of sampler tasks that failed through their own error.

        A new model can be promoted before the last trajectory finishes. Keep only the recipe names of pending
        trials so that a promotion never discounts the denominator before the numerator arrives.
        """
        pending = {entry['cohort_id'] for entry in cohort_status['open']} if cohort_status is not None else set()
        for result in (*sampler_results, *failed):
            metadata = result.get_metadata() if isinstance(result, MoleculesObject) else {}
            cohort = metadata.get('cohort_id')
            if cohort in pending:
                self._pending.setdefault(cohort, []).append(metadata.get('adaptive_recipe'))
            else:
                self._credit(metadata.get('adaptive_recipe'), 1)
        for cohort in self._pending.keys() - pending:
            for recipe in self._pending.pop(cohort):
                self._credit(recipe, 1)
        for frame in labeled_frames:
            if isinstance(frame, MoleculesObject):
                self._credit(frame.get_metadata().get('adaptive_recipe'), 0)

    def new_generation(self):
        """A new model was promoted: older outcomes count ``adaptive_memory`` as much."""
        for levels in self.levels.values():
            for pair in levels.values():
                pair[0] *= self.memory
                pair[1] *= self.memory

    def update(self, status, builder_config, revisit_frames=None):
        """Read the recipes or factors from the current builder configuration and write counts and probabilities to
        ``status``. ``revisit_frames`` are the run's :class:`~alframework.tools.revisit_frames.RevisitFrames`, if a
        recipe starts from them.

        A recipe, factor or level added by an edit starts with no counts; a removed one is dropped.
        """
        factors = factor_settings(builder_config)
        adaptation = adaptation_settings(builder_config)
        self.memory = adaptation['adaptive_memory']
        model = status.get('current_model_id')
        if self._model is not None and self._model != model:
            self.new_generation()
        self._model = model
        if self._held is not None:
            self.levels, self._held = _held_counts(self._held, RECIPES in factors), None
        self.levels = {factor: {level: self.levels.get(factor, {}).get(level, [0.0, 0.0]) for level in levels}
                       for factor, levels in factors.items()}
        idle = {name for name, settings in revisiting_recipes(builder_config, factors).items()
                if revisit_frames is None or not revisit_frames.count(status, recent_rounds(settings))}
        self.chances = {factor: recipe_probabilities(levels, self.levels[factor], adaptation['adaptive_fraction'], idle)
                        for factor, levels in factors.items()}
        status[COUNTS] = self.counts
        status[PROBABILITIES] = self.probabilities

    def describe(self):
        """One line: each recipe's (or level's) probability, and its labels and trials, older generations counting
        less."""
        parts = []
        for factor in sorted(self.levels):
            recipes = ', '.join(f'{level} {self.chances.get(factor, {}).get(level, 0):.2f} ({pair[0]:g}/{pair[1]:g})'
                                for level, pair in sorted(self.levels[factor].items()))
            parts.append(recipes if factor == RECIPES else f'{factor}: {recipes}')
        return '; '.join(parts)
