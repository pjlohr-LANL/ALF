"""Adaptive builder choices: each structure's builder settings come from recipes that sampling outcomes reweight.

``adaptive_builder_task`` runs other builder tasks. Its configuration names a builder and its configuration file with
the master configuration's keys, ``builder_task`` and ``builder_config_path``, and lists the choices: settings that
replace the file's top-level keys, as sampling windows do. A recipe can name a builder and a file of its own instead.
ALF reads the files into ``builder_config`` when it loads the run's configurations
(:func:`alframework.tools.config.load_workflow_configs`), so an edit to one during a run is noticed and builder workers
never read them. The coordinator counts, for each choice, the structures that came back
from sampling and the frames of theirs sent to QM, and draws choices that yield more labels per structure more often
(:mod:`alframework.tools.adaptive_recipes`).

For one choice, name a set of recipes. For several, name the levels of each factor and optionally exclude
combinations. Each molecule ID draws a level independently for each factor, conditional on the allowed
combinations. A recipe or level overrides the wrapped builder's settings. Levels of several factors merge into one
configuration, so only recipes can name builders of their own.

An ID's choices follow from the ID, ``seed`` and the current probabilities, so they don't depend on how IDs were
grouped into tasks. Each structure records ``adaptive_recipe`` (the recipe's name, or ``{factor: level}``) and
``adaptive_recipe_probability``, the probability of drawing it. When the wrapped builder raises for one choice, the
task still returns what the others built, and the coordinator draws the missing IDs' choices again to count them.
"""

import inspect
import itertools
import logging
import math
import os
from bisect import bisect_right

from parsl.app.errors import RemoteExceptionWrapper

from alframework.builders.rng import seeded_rng
from alframework.tools.builder_outputs import builder_outputs, builds_batches
from alframework.tools.capabilities import declared, validate_task_config
from alframework.tools.config import (build_input_dict, finite_float, integer, load_module_from_config,
                                     resolve_directory_keys)
from alframework.tools.revisit_frames import REVISIT_FRAMES
from alframework.tools.tasks import alf_task

logger = logging.getLogger(__name__)

#: Capability that turns on feedback in the coordinator.
ADAPTIVE_RECIPES = 'adaptive_recipes'
#: How the choices adapt, with the defaults.
DEFAULT_ADAPTATION = {'adaptive_fraction': 0.8, 'adaptive_memory': 0.5, 'seed': 0}
#: The settings that name a builder and its configuration file, as in the master configuration.
BUILDER_KEYS = ('builder_task', 'builder_config_path')
#: What loading the configuration adds beside ``builder_config_path``.
LOADED_KEYS = ('builder_config', 'builder_config_dir')
#: Top-level builder settings.
CONFIG_KEYS = (*BUILDER_KEYS, 'recipes', 'factors', 'exclude', *DEFAULT_ADAPTATION)
#: Settings shared by recipes and factor levels. Recipes also take BUILDER_KEYS.
LEVEL_KEYS = ('share', 'settings')
#: A ``recipes`` configuration is one factor with this name, which no named factor can have.
RECIPES = ''
#: Bound the enumerations for exclusion draws and for validation by a wrapped builder.
MAX_COMBINATIONS = 100_000
#: What an inner builder can take besides its configuration's keys.
ID_KEYS = ('moleculeid', 'moleculeids', 'builder_config')
#: Context shared with the wrapped builder.
CONTEXT_KEYS = ('master_directory', 'current_model_id', 'h5_path', 'current_h5_id', 'earlier_molecule_ids',
                'status_path')


def level_settings(levels, noun, missing, own_builders=False):
    """``{name: {"share": s, "settings": {...}}}``, checked, with the default share 1 and no settings.

    ``noun`` names a level in errors ("recipe", "factor 'cell' level"); ``missing`` is the error for no levels. With
    ``own_builders``, a level can name a builder, whose keys are kept too.
    """
    accepted = (*LEVEL_KEYS, *BUILDER_KEYS) if own_builders else LEVEL_KEYS
    if not isinstance(levels, dict) or not levels:
        raise ValueError(missing)
    checked = {}
    for name, level in levels.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f'Adaptive builder {noun} names must be nonempty strings. Received {name!r}.')
        level = {} if level is None else level
        unknown = set(level) - {*accepted, *(LOADED_KEYS if own_builders else ())} if isinstance(level, dict) else True
        if unknown:
            raise ValueError(f'Adaptive builder {noun} {name!r} takes {list(accepted)}. Received {level!r}.'
                             + ('' if own_builders else ' To choose between builders, use recipes.'))
        share = finite_float(level.get('share', 1.0), f'{noun} {name!r}.share', positive=True)
        settings = level.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'Adaptive builder {noun} {name!r} settings must be a dictionary. Received {settings!r}.')
        builder = {key: level[key] for key in (*BUILDER_KEYS, *LOADED_KEYS) if key in level}
        if builder and 'builder_task' not in builder:
            raise ValueError(f'Adaptive builder {noun} {name!r} names a builder_config_path without a builder_task. '
                             'Name its builder too, or use its settings to replace keys of the shared file.')
        checked[name] = {'share': share, 'settings': settings, **builder}
    total = sum(option['share'] for option in checked.values())
    if not math.isfinite(total) or any(option['share'] / total == 0 for option in checked.values()):
        raise ValueError(f'Adaptive builder {noun} shares have an unusable range. Rescale them to moderate values.')
    return checked


def recipe_settings(builder_config):
    """``{name: {"share": s, "settings": {...}}}`` from ``recipes``, checked, with the builder a recipe names."""
    return level_settings((builder_config or {}).get('recipes'), 'recipe',
                          'An adaptive builder needs "recipes": a dictionary of named recipes.', own_builders=True)


def factor_settings(builder_config):
    """``{factor: {level: {"share": s, "settings": {...}}}}``, checked; ``recipes`` are one factor, named ``''``."""
    config = builder_config or {}
    if ('recipes' in config) == ('factors' in config):
        raise ValueError('An adaptive builder takes exactly one of "recipes", for one choice, and "factors", for '
                         'several drawn separately.')
    if 'recipes' in config:
        return {RECIPES: recipe_settings(config)}
    factors = config['factors']
    if not isinstance(factors, dict) or not factors:
        raise ValueError('Adaptive builder "factors" must be a dictionary of named factors, each a dictionary of '
                         'named levels.')
    checked = {}
    for factor, levels in factors.items():
        if not isinstance(factor, str) or not factor:
            raise ValueError('Adaptive builder factor names must be nonempty strings.')
        checked[factor] = level_settings(levels, f'factor {factor!r} level',
                                         f'Adaptive builder factor {factor!r} needs a dictionary of named levels.')
    owners = {}
    for factor, levels in checked.items():
        for key in sorted(_keys(levels)):
            if key in owners:
                shared = sorted(set(_keys(checked[owners[key]])) & set(_keys(levels)))
                raise ValueError(f'Adaptive builder factors {owners[key]!r} and {factor!r} both set {shared}; a key '
                                 'belongs to one factor. Make one factor whose levels set them together.')
            owners[key] = factor
    return checked


def _keys(levels):
    return {key for level in levels.values() for key in level['settings']}


def exclusion_settings(builder_config, factors):
    """The ``exclude`` entries as ``[{factor: {levels}}]``, checked against ``factors``."""
    entries = (builder_config or {}).get('exclude')
    if entries is None:
        return []
    if RECIPES in factors:
        raise ValueError('Adaptive builder "exclude" goes with "factors"; to stop building a recipe, remove it.')
    if not isinstance(entries, list):
        raise ValueError('Adaptive builder "exclude" must be a list of combinations.')
    checked = []
    for entry in entries:
        if not isinstance(entry, dict) or len(entry) < 2:
            raise ValueError(f'Each "exclude" entry names levels of two or more factors; received {entry!r}. To never '
                             'build a level, remove it.')
        pattern = {}
        for factor, levels in entry.items():
            if factor not in factors:
                raise ValueError(f'"exclude" names unknown factor {factor!r}; the factors are {sorted(factors)}.')
            levels = [levels] if isinstance(levels, str) else levels
            if (not isinstance(levels, list) or not levels
                    or any(not isinstance(level, str) or level not in factors[factor] for level in levels)):
                raise ValueError(f'"exclude" entry {entry!r}: factor {factor!r} has levels {sorted(factors[factor])}.')
            pattern[factor] = frozenset(levels)
        checked.append(pattern)
    return checked


def excluded_factors(exclusions):
    """The factors ``exclude`` names, drawn together."""
    return sorted({factor for pattern in exclusions for factor in pattern})


def adaptation_settings(builder_config):
    """``adaptive_fraction``, ``adaptive_memory`` and ``seed``, checked, with their defaults."""
    settings = {key: builder_config.get(key, default) for key, default in DEFAULT_ADAPTATION.items()}
    fraction = finite_float(settings['adaptive_fraction'], 'adaptive_fraction', minimum=0, maximum=1)
    if fraction == 1:
        raise ValueError('adaptive_fraction must be below 1. Received 1, which would leave nothing for the starting '
                         'shares, so a recipe that yields no label at first might never be built again.')
    return {
        'adaptive_fraction': fraction,
        'adaptive_memory': finite_float(settings['adaptive_memory'], 'adaptive_memory', minimum=0, maximum=1),
        'seed': integer(settings['seed'], 'seed', minimum=0),
    }


def starting_shares(recipes, idle=()):
    """Each recipe's (or level's) fraction of the configured shares. The ``idle`` ones, which can't build yet, get 0."""
    total = sum(recipe['share'] for name, recipe in recipes.items() if name not in idle)
    return {name: 0.0 if name in idle else recipe['share'] / total for name, recipe in recipes.items()}


def file_settings(block):
    """The settings read from ``block``'s ``builder_config_path``, or none without one."""
    if block.get('builder_config_path') is not None and 'builder_config' not in block:
        raise ValueError(f"builder_config_path {block['builder_config_path']!r} hasn't been read. Load the "
                         'configuration with alframework.tools.config.load_workflow_configs, or give the settings '
                         'as builder_config.')
    settings = block.get('builder_config', {})
    if not isinstance(settings, dict):
        raise ValueError(f'The file builder_config_path names must hold a dictionary of settings. '
                         f'Received {settings!r}.')
    return settings


def builder_block(builder_config, drawn, factors):
    """What names the builder of the ``drawn`` levels: the recipe, when it has a builder of its own, else
    ``builder_config``."""
    recipe = factors[RECIPES][drawn[RECIPES]] if RECIPES in drawn else {}
    return recipe if 'builder_task' in recipe else builder_config


def choices_by_builder(builder_config, factors):
    """``[(block, factors)]``: each block that names a builder (:func:`builder_block`), with the choices it builds."""
    if RECIPES not in factors:
        return [(builder_config, factors)]
    recipes = factors[RECIPES]
    shared = {name: recipe for name, recipe in recipes.items() if 'builder_task' not in recipe}
    own = [(recipe, {RECIPES: {name: recipe}}) for name, recipe in recipes.items() if name not in shared]
    if shared:
        return [(builder_config, {RECIPES: shared}), *own]
    unused = [key for key in BUILDER_KEYS if builder_config.get(key) is not None]
    if unused:
        raise ValueError(f'Every adaptive builder recipe names its own builder_task, so nothing uses the top-level '
                         f'{" and ".join(unused)}. Remove {"it" if len(unused) == 1 else "them"}.')
    return own


def merged_config(builder_config, drawn, factors, master_directory=None):
    """The configuration of the builder that builds the ``drawn`` levels (``{factor: level}``): its file's settings,
    with each level's settings replacing its keys.

    With ``master_directory``, a level's ``*dir`` and ``*path`` keys resolve as a configuration file's top-level keys
    do. Each level's are resolved before they replace the file's, whose ``*path`` would otherwise win over a level's
    ``*dir``.
    """
    directory = master_directory if master_directory is not None else os.getcwd() + os.sep
    config = resolve_directory_keys(dict(file_settings(builder_block(builder_config, drawn, factors))), directory)
    for factor, level in sorted(drawn.items()):
        config.update(resolve_directory_keys(dict(factors[factor][level]['settings']), directory))
    return config


def _value(seed, factor, moleculeid):
    # Give each factor a stream independent of the wrapped builder and of any other factors.
    return seeded_rng(seed, repr((factor, moleculeid))).random()


def _pick(value, keys, weights):
    total, cumulative, picked = sum(weights), 0.0, None
    for key, weight in zip(keys, weights):
        if weight:  # Rounding must not leave the last draw to a key that can't be drawn.
            picked = key
            cumulative += weight / total
            if value < cumulative:
                break
    return picked


def draw_recipe(moleculeid, probabilities, seed=0):
    """The recipe molecule ``moleculeid`` builds, from a hash of the ID and seed against the cumulative
    probabilities."""
    names = sorted(probabilities)
    return _pick(_value(seed, RECIPES, moleculeid), names, [probabilities[name] for name in names])


def allowed_combinations(probabilities, constrained, exclusions):
    """The ``constrained`` factors' combinations that no exclusion matches, in sorted order, with their shares."""
    combinations, weights = [], []
    for combination in itertools.product(*(sorted(probabilities[factor]) for factor in constrained)):
        chosen = dict(zip(constrained, combination))
        if any(all(chosen[factor] in levels for factor, levels in pattern.items()) for pattern in exclusions):
            continue
        combinations.append(combination)
        weights.append(math.prod(probabilities[factor][level] for factor, level in chosen.items()))
    total = sum(weights)
    if combinations and not total:
        raise ValueError('The probabilities of all allowed combinations underflowed. '
                         'Rescale the shares in factors or relax the exclusions.')
    return combinations, [weight / total for weight in weights]


class LevelDraw:
    """Draws each molecule ID's level of every factor, never an excluded combination.

    A factor no exclusion names draws its level from its own hash of the ID; a ``recipes`` configuration's draw is
    :func:`draw_recipe`'s. The factors exclusions name draw one of their allowed combinations together, each as likely
    as the product of its levels' probabilities.
    """

    def __init__(self, probabilities, exclusions=(), seed=0):
        self.probabilities = {}
        for factor, levels in probabilities.items():
            total = sum(levels.values())
            self.probabilities[factor] = {level: p / total for level, p in levels.items()}
        self.seed = seed
        self.constrained = excluded_factors(exclusions)
        self.free = sorted(set(self.probabilities) - set(self.constrained))
        self.combinations, self.shares = allowed_combinations(self.probabilities, self.constrained, exclusions)
        # A large set of admissible combinations only needs one cumulative sum per builder task.
        self._cumulative = list(itertools.accumulate(self.shares))

    def __call__(self, moleculeid):
        """``({factor: level}, probability)`` for ``moleculeid``."""
        drawn, probability = {}, 1.0
        for factor in self.free:
            levels = sorted(self.probabilities[factor])
            level = _pick(_value(self.seed, factor, moleculeid), levels,
                          [self.probabilities[factor][name] for name in levels])
            drawn[factor] = level
            probability *= self.probabilities[factor][level]
        if self.constrained:
            value = _value(self.seed, tuple(self.constrained), moleculeid)
            index = bisect_right(self._cumulative, value, hi=len(self.shares) - 1)
            drawn.update(zip(self.constrained, self.combinations[index]))
            probability *= self.shares[index]
        return drawn, probability


def current_probabilities(factors, probabilities, idle=()):
    """Per factor, the coordinator's probabilities when they cover exactly its levels, else its starting shares
    without the ``idle`` levels (in a preview, and in the loop pass after an edit adds or removes a level).

    ``probabilities`` is as the status holds it: ``{recipe: p}`` for recipes, ``{factor: {level: p}}`` for factors.
    """
    held = probabilities if isinstance(probabilities, dict) else {}
    held = {RECIPES: held} if RECIPES in factors else held
    current = {}
    for factor, levels in factors.items():
        given = held.get(factor)
        if (isinstance(given, dict) and set(given) == set(levels)
                and all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p >= 0
                        for p in given.values()) and any(given.values())):
            current[factor] = dict(given)
        else:
            current[factor] = starting_shares(levels, idle)
    return current


def current_draw(builder_config, probabilities):
    """The :class:`LevelDraw` of a builder task given ``probabilities`` (see :func:`current_probabilities`)."""
    factors = factor_settings(builder_config)
    current = current_probabilities(factors, probabilities, idle=revisiting_recipes(builder_config, factors))
    return LevelDraw(current, exclusion_settings(builder_config, factors), adaptation_settings(builder_config)['seed'])


def recorded_recipe(drawn):
    """How ``adaptive_recipe`` records the ``drawn`` levels: a recipe's name, or ``{factor: level}``."""
    return drawn[RECIPES] if RECIPES in drawn else dict(drawn)


def inner_builder(block):
    """The builder task that ``block`` names."""
    name = block.get('builder_task')
    if not isinstance(name, str):
        raise ValueError('An adaptive builder needs "builder_task", the import path of the builder task to run, at the '
                         'top level or in every recipe.')
    try:
        task = load_module_from_config(block, 'builder_task')
        parameters = inspect.signature(getattr(task, 'func', task)).parameters
    except (ImportError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'builder_task {name!r} must name an importable builder task. {error}') from error
    if not {'moleculeid', 'moleculeids'}.intersection(parameters):
        raise ValueError(f'builder_task {name!r} must accept moleculeid or moleculeids.')
    return task


def _recipe_tasks(builder_config, factors):
    """``{name: (task, settings)}``: each recipe's builder task, and the settings it gets."""
    tasks = {}
    for name, recipe in factors.get(RECIPES, {}).items():
        block = builder_block(builder_config, {RECIPES: name}, factors)
        tasks[name] = inner_builder(block), {**file_settings(block), **recipe['settings']}
    return tasks


def revisiting_recipes(builder_config, factors):
    """``{name: settings}`` of the recipes whose builder starts from sampled frames, so they can't build before there
    are any."""
    return {name: settings for name, (task, settings) in _recipe_tasks(builder_config, factors).items()
            if REVISIT_FRAMES in declared(task)}


def wrapped_settings(builder_config):
    """``[(task, settings)]``: the builder task of each recipe with the settings it gets, or the builder of all
    factors with every setting that their levels give it."""
    factors = factor_settings(builder_config)
    if RECIPES in factors:
        return list(_recipe_tasks(builder_config, factors).values())
    settings = dict(file_settings(builder_config))
    for levels in factors.values():
        for level in levels.values():
            settings.update(level['settings'])
    return [(inner_builder(builder_config), settings)]


def _describe(drawn):
    if RECIPES in drawn:
        return f'recipe {drawn[RECIPES]!r}'
    return 'levels ' + ', '.join(f'{factor}={level}' for factor, level in sorted(drawn.items()))


def check_frame_handoff(master_config):
    """Adaptive draws need the sampler's recipe metadata on the coordinator."""
    reference = (master_config or {}).get('data_by_reference')
    if isinstance(reference, dict) and reference.get('sampler_frames'):
        raise ValueError('Adaptive builder choices need metadata on the coordinator. '
                         'Set data_by_reference.sampler_frames to false or choose a different builder.')


def validate_adaptive_builder_config(builder_config, master_config=None):
    """Check the choices, exclusions and adaptation settings, and that each builder can run with every combination of
    the choices it builds."""
    check_frame_handoff(master_config)
    if not isinstance(builder_config, dict):
        raise ValueError(f'An adaptive builder needs a configuration dictionary. Received {builder_config!r}.')
    unknown = set(builder_config) - {*CONFIG_KEYS, *LOADED_KEYS}
    if unknown:
        raise ValueError(f'Unknown adaptive builder settings {sorted(unknown)}; it takes {list(CONFIG_KEYS)}.')
    factors = factor_settings(builder_config)
    exclusions = exclusion_settings(builder_config, factors)
    adaptation_settings(builder_config)
    constrained = excluded_factors(exclusions)
    size = math.prod(len(factors[factor]) for factor in constrained)
    if size > MAX_COMBINATIONS:
        raise ValueError(f'"exclude" names factors {constrained}, which span {size} combinations; the most it can is '
                         f'{MAX_COMBINATIONS}. Name fewer factors in exclusions, or fewer levels.')
    probabilities = {factor: starting_shares(levels) for factor, levels in factors.items()}
    combinations, _ = allowed_combinations(probabilities, constrained, exclusions)
    if not combinations:
        raise ValueError('Adaptive builder "exclude" leaves no combination to build.')
    for block, choices in choices_by_builder(builder_config, factors):
        try:
            inner = inner_builder(block)
            if ADAPTIVE_RECIPES in declared(inner):
                raise ValueError('An adaptive builder wraps an ordinary builder, not another adaptive builder.')
            file_settings(block)
        except ValueError as error:
            if block is builder_config:
                raise
            raise ValueError(f'Adaptive builder {_describe({RECIPES: next(iter(choices[RECIPES]))})}: '
                             f'{error}') from error
        _check_combinations(inner, block, choices, constrained, combinations, master_config)
    if all(REVISIT_FRAMES in declared(task) for task, _ in wrapped_settings(builder_config)):
        raise ValueError('Every adaptive builder choice starts from sampled frames, and the bootstrap has none. Add a '
                         'recipe with another builder.')


def _check_combinations(inner, block, factors, constrained, combinations, master_config):
    """Check that ``inner``, the builder ``block`` names, can run with every combination of ``factors``.
    ``combinations`` are the allowed ones of the ``constrained`` factors."""
    # A placeholder directory without a master configuration: what matters here is the *dir key a *path key adds.
    directory = (master_config or {}).get('master_directory') or ''
    given = set(resolve_directory_keys(dict(file_settings(block)), directory))
    provided = {factor: {level: set(resolve_directory_keys(dict(settings['settings']), directory))
                         for level, settings in levels.items()} for factor, levels in factors.items()}
    # A key every combination sets: the file or the ID and context set it, or every level of some factor does.
    available = {*ID_KEYS, *CONTEXT_KEYS, *given, *(key for levels in provided.values()
                                                   for key in set.intersection(*levels.values()))}
    parameters = inspect.signature(getattr(inner, 'func', inner)).parameters
    missing = [key for key, parameter in parameters.items()
               if parameter.default is inspect.Parameter.empty
               and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD) and key not in available]
    # Exclusions can rule out every combination missing a required argument. Only enumerate constrained
    # factors, since the remaining factors are independent and can each supply a witness.
    for key in missing:
        for combination in combinations:
            lacking = dict(zip(constrained, combination))
            if any(key in provided[factor][level] for factor, level in lacking.items()):
                continue
            for factor, levels in provided.items():
                if factor not in lacking:
                    lacking[factor] = next(level for level, names in sorted(levels.items()) if key not in names)
            unset = [k for k in missing if not any(k in provided[f][level] for f, level in lacking.items())]
            raise ValueError(f'Adaptive builder {_describe(lacking)}: {block["builder_task"]} needs {unset}. '
                             'Supply the missing settings in the file builder_config_path names or in the indicated '
                             'choices.')
    if getattr(getattr(inner, 'func', inner), 'validate_config', None) is not None:
        independent = sorted(set(factors) - set(constrained))
        size = len(combinations) * math.prod(len(factors[name]) for name in independent)
        if size > MAX_COMBINATIONS:
            raise ValueError(f"builder_task {block['builder_task']!r} would check {size} allowed combinations. "
                             f"Reduce the number of recipes or levels to allow at most {MAX_COMBINATIONS}.")
        for combination in combinations:
            for levels in itertools.product(*(sorted(factors[name]) for name in independent)):
                drawn = dict(zip(constrained, combination))
                drawn.update(zip(independent, levels))
                config = merged_config(block, drawn, factors, directory)
                try:
                    validate_task_config(inner, config, master_config)
                except ValueError as exc:
                    raise ValueError(f'Adaptive builder {_describe(drawn)} failed validation. {exc}') from exc


@alf_task('builder', declares=(ADAPTIVE_RECIPES,), validate_config=validate_adaptive_builder_config,
          wrapped_settings=wrapped_settings)
def adaptive_builder_task(moleculeid=None, moleculeids=None, builder_config=None, adaptive_recipe_probabilities=None,
                          master_directory=None, current_model_id=None, h5_path=None, current_h5_id=0,
                          earlier_molecule_ids=0, status_path=None):
    """Build each molecule ID with the recipe, or the level of every factor, it draws, through that choice's
    builder.

    ``adaptive_recipe_probabilities`` comes from the coordinator's status; without it, the starting shares apply. An
    error in the wrapped builder costs only the structures of that call, and is raised when no other call built any.
    """
    plural = moleculeids is not None
    ids = list(moleculeids) if plural else [moleculeid]
    factors = factor_settings(builder_config)
    draw = current_draw(builder_config, adaptive_recipe_probabilities)
    context = dict(master_directory=master_directory, current_model_id=current_model_id, h5_path=h5_path,
                   current_h5_id=current_h5_id, earlier_molecule_ids=earlier_molecule_ids, status_path=status_path)
    groups = {}
    for identifier in ids:
        drawn, probability = draw(identifier)
        groups.setdefault(tuple(sorted(drawn.items())), (probability, []))[1].append(identifier)
    built, failure = {}, None
    for key in sorted(groups):
        probability, members = groups[key]
        drawn = dict(key)
        block = builder_block(builder_config, drawn, factors)
        inner = inner_builder(block)
        function = getattr(inner, 'func', inner)
        config = merged_config(builder_config, drawn, factors, master_directory)
        calls = [members] if builds_batches(inner) else [[identifier] for identifier in members]
        for group in calls:
            given = {'moleculeid': group[0], 'moleculeids': group, 'builder_config': config}
            inputs = build_input_dict(function, [given, config, context], raise_on_fail=True)
            try:
                output = function(**inputs)
                if isinstance(output, RemoteExceptionWrapper):
                    output.reraise()
            except Exception as error:
                logger.warning('Adaptive builder %s could not build %s', _describe(drawn), group, exc_info=True)
                failure = failure or error
                continue
            requested = set(group)
            for structure in builder_outputs(output, block['builder_task']):
                identifier = structure.get_moleculeid()
                if identifier not in requested or identifier in built:
                    raise ValueError(f"builder_task {block['builder_task']!r} returned an unexpected "
                                     f"or duplicate ID {identifier!r}. Keep the requested molecule IDs.")
                structure.update_metadata({'adaptive_recipe': recorded_recipe(drawn),
                                           'adaptive_recipe_probability': probability})
                built[identifier] = structure
    if failure is not None and not built:
        raise failure
    # Grouping by choices must not reorder the coordinator's inputs to the sampler.
    structures = [built[identifier] for identifier in ids if identifier in built]
    return structures if plural or not structures else structures[0]
