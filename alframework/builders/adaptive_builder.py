"""Adaptive builder choices: each structure's builder settings come from choices that sampling outcomes reweight.

``adaptive_builder_task`` wraps another builder task. Its configuration names that builder, a base configuration,
and the choices: settings that replace the base's top-level keys, as sampling windows do. Their ``*dir`` and
``*path`` keys resolve against ``master_directory``, as a configuration file's top-level keys do. The coordinator
counts, for each choice, the structures that came back from sampling and the frames of theirs sent to QM, and draws
choices that yield more labels per structure more often (:mod:`alframework.tools.builder_arms`).

For one choice, name a set of arms. For several, name the levels of each factor and optionally exclude
combinations. Each molecule ID draws a level independently for each factor, conditional on the allowed
combinations. An arm or level overrides the base builder's settings.

An ID's choices follow from the ID, ``seed`` and the current probabilities, so they don't depend on how IDs were
grouped into tasks. Each structure records ``builder_arm`` (the arm's name, or ``{factor: level}``) and
``builder_arm_probability``, the probability of drawing it. When the wrapped builder raises for one choice, the task
still returns what the others built, and the coordinator draws the missing IDs' choices again to count them.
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
from alframework.tools.tasks import alf_task

logger = logging.getLogger(__name__)

#: Capability that turns on feedback in the coordinator.
BUILDER_ARMS = 'builder_arms'
#: Top-level builder settings.
CONFIG_KEYS = ('builder', 'base', 'arms', 'factors', 'exclude', 'adaptation')
#: Settings shared by arms and factor levels.
LEVEL_KEYS = ('weight', 'settings')
#: Defaults for the adaptation block.
DEFAULT_ADAPTATION = {'exploration': 0.2, 'memory': 0.5, 'seed': 0}
#: An ``arms`` configuration is one factor with this name, which no named factor can have.
ARMS = ''
#: Bound the enumerations for exclusion draws and for validation by a wrapped builder.
MAX_COMBINATIONS = 100_000
#: What an inner builder can take besides its configuration's keys.
ID_KEYS = ('moleculeid', 'moleculeids', 'builder_config')
#: Context shared with the wrapped builder.
CONTEXT_KEYS = ('master_directory', 'current_model_id', 'h5_path', 'current_h5_id', 'earlier_molecule_ids')


def level_settings(levels, noun, missing):
    """``{name: {"weight": w, "settings": {...}}}``, checked, with the default weight 1 and no settings.

    ``noun`` names a level in errors ("arm", "factor 'cell' level"); ``missing`` is the error for no levels.
    """
    if not isinstance(levels, dict) or not levels:
        raise ValueError(missing)
    checked = {}
    for name, level in levels.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f'Adaptive builder {noun} names must be nonempty strings. Received {name!r}.')
        level = {} if level is None else level
        if not isinstance(level, dict) or set(level) - set(LEVEL_KEYS):
            raise ValueError(f'Adaptive builder {noun} {name!r} takes {list(LEVEL_KEYS)}. Received {level!r}.')
        weight = finite_float(level.get('weight', 1.0), f'{noun} {name!r}.weight', positive=True)
        settings = level.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'Adaptive builder {noun} {name!r} settings must be a dictionary. Received {settings!r}.')
        checked[name] = {'weight': weight, 'settings': settings}
    total = sum(option['weight'] for option in checked.values())
    if not math.isfinite(total) or any(option['weight'] / total == 0 for option in checked.values()):
        raise ValueError(f'Adaptive builder {noun} weights have an unusable range. Rescale them to moderate values.')
    return checked


def arm_settings(builder_config):
    """``{name: {"weight": w, "settings": {...}}}`` from ``arms``, checked."""
    return level_settings((builder_config or {}).get('arms'), 'arm',
                          'An adaptive builder needs "arms": a dictionary of named arms.')


def factor_settings(builder_config):
    """``{factor: {level: {"weight": w, "settings": {...}}}}``, checked; ``arms`` are one factor, named ``''``."""
    config = builder_config or {}
    if ('arms' in config) == ('factors' in config):
        raise ValueError('An adaptive builder takes exactly one of "arms", for one choice, and "factors", for '
                         'several drawn separately.')
    if 'arms' in config:
        return {ARMS: arm_settings(config)}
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
    if ARMS in factors:
        raise ValueError('Adaptive builder "exclude" goes with "factors"; to stop building an arm, remove it.')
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
    """``exploration``, ``memory`` and ``seed``, checked, with their defaults."""
    block = builder_config.get('adaptation', {})
    if not isinstance(block, dict) or set(block) - set(DEFAULT_ADAPTATION):
        raise ValueError(f'adaptation takes {list(DEFAULT_ADAPTATION)}. Received {block!r}.')
    settings = {**DEFAULT_ADAPTATION, **block}
    return {
        'exploration': finite_float(settings['exploration'], 'adaptation.exploration', maximum=1, positive=True),
        'memory': finite_float(settings['memory'], 'adaptation.memory', minimum=0, maximum=1),
        'seed': integer(settings['seed'], 'adaptation.seed', minimum=0),
    }


def base_probabilities(arms):
    """Each arm's (or level's) share of the configured weights."""
    total = sum(arm['weight'] for arm in arms.values())
    return {name: arm['weight'] / total for name, arm in arms.items()}


def merged_config(builder_config, drawn, factors=None, master_directory=None):
    """The inner builder's configuration for the ``drawn`` levels (``{factor: level}``, or an arm's name): the base,
    with each level's settings replacing its keys.

    With ``master_directory``, its ``*dir`` and ``*path`` keys resolve as a configuration file's top-level keys do.
    """
    factors = factor_settings(builder_config) if factors is None else factors
    drawn = {ARMS: drawn} if isinstance(drawn, str) else drawn
    config = dict(builder_config.get('base') or {})
    for factor, level in sorted(drawn.items()):
        config.update(factors[factor][level]['settings'])
    directory = master_directory if master_directory is not None else os.getcwd() + os.sep
    return resolve_directory_keys(config, directory)


def _value(seed, factor, moleculeid):
    # Give each factor a stream independent of the wrapped builder and of any other factors.
    return seeded_rng(seed, repr((factor, moleculeid))).random()


def _pick(value, keys, weights):
    total, cumulative = sum(weights), 0.0
    for key, weight in zip(keys, weights):
        cumulative += weight / total
        if value < cumulative:
            return key
    return keys[-1]


def draw_arm(moleculeid, probabilities, seed=0):
    """The arm molecule ``moleculeid`` builds, from a hash of the ID and seed against the cumulative probabilities."""
    names = sorted(probabilities)
    return _pick(_value(seed, ARMS, moleculeid), names, [probabilities[name] for name in names])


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
                         'Rescale the weights in factors or relax the exclusions.')
    return combinations, [weight / total for weight in weights]


class LevelDraw:
    """Draws each molecule ID's level of every factor, never an excluded combination.

    A factor no exclusion names draws its level from its own hash of the ID; an ``arms`` configuration's draw is
    :func:`draw_arm`'s. The factors exclusions name draw one of their allowed combinations together, each as likely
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


def current_probabilities(factors, probabilities):
    """Per factor, the coordinator's probabilities when they cover exactly its levels, else its weights' shares
    (before the first model, and in the loop pass after an edit adds or removes a level).

    ``probabilities`` is as the status holds it: ``{arm: p}`` for arms, ``{factor: {level: p}}`` for factors.
    """
    held = probabilities if isinstance(probabilities, dict) else {}
    held = {ARMS: held} if ARMS in factors else held
    current = {}
    for factor, levels in factors.items():
        given = held.get(factor)
        if (isinstance(given, dict) and set(given) == set(levels)
                and all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p > 0
                        for p in given.values())):
            current[factor] = dict(given)
        else:
            current[factor] = base_probabilities(levels)
    return current


def current_draw(builder_config, probabilities):
    """The :class:`LevelDraw` of a builder task given ``probabilities`` (see :func:`current_probabilities`)."""
    factors = factor_settings(builder_config)
    return LevelDraw(current_probabilities(factors, probabilities), exclusion_settings(builder_config, factors),
                     adaptation_settings(builder_config)['seed'])


def recorded_arm(drawn):
    """How ``builder_arm`` records the ``drawn`` levels: an arm's name, or ``{factor: level}``."""
    return drawn[ARMS] if ARMS in drawn else dict(drawn)


def inner_builder(builder_config):
    """The wrapped builder task."""
    if not isinstance((builder_config or {}).get('builder'), str):
        raise ValueError('An adaptive builder needs "builder": the import path of the builder task it wraps.')
    try:
        task = load_module_from_config(builder_config, 'builder')
        parameters = inspect.signature(getattr(task, 'func', task)).parameters
    except (ImportError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"builder {builder_config['builder']!r} must name an importable builder task. "
                         f"{error}") from error
    if not {'moleculeid', 'moleculeids'}.intersection(parameters):
        raise ValueError(f"builder {builder_config['builder']!r} must accept moleculeid or moleculeids.")
    return task


def wrapped_settings(builder_config):
    """The wrapped builder task, and every setting that the base and the choices give it."""
    settings = dict(builder_config.get('base') or {})
    for levels in factor_settings(builder_config).values():
        for level in levels.values():
            settings.update(level['settings'])
    return inner_builder(builder_config), settings


def _describe(drawn):
    if ARMS in drawn:
        return f'arm {drawn[ARMS]!r}'
    return 'levels ' + ', '.join(f'{factor}={level}' for factor, level in sorted(drawn.items()))


def check_frame_handoff(master_config):
    """Adaptive draws need the sampler's arm metadata on the coordinator."""
    reference = (master_config or {}).get('data_by_reference')
    if isinstance(reference, dict) and reference.get('sampler_frames'):
        raise ValueError('Adaptive builder choices need metadata on the coordinator. '
                         'Set data_by_reference.sampler_frames to false or choose a different builder.')


def validate_adaptive_builder_config(builder_config, master_config=None):
    """Check the choices, exclusions and adaptation settings, and that the inner builder can run with every
    combination of them."""
    check_frame_handoff(master_config)
    if not isinstance(builder_config, dict):
        raise ValueError(f'An adaptive builder needs a configuration dictionary. Received {builder_config!r}.')
    unknown = set(builder_config) - set(CONFIG_KEYS)
    if unknown:
        raise ValueError(f'Unknown adaptive builder settings {sorted(unknown)}; it takes {list(CONFIG_KEYS)}.')
    if not isinstance(builder_config.get('base', {}), dict):
        raise ValueError('Adaptive builder "base" must be a dictionary: the inner builder\'s configuration.')
    factors = factor_settings(builder_config)
    exclusions = exclusion_settings(builder_config, factors)
    adaptation_settings(builder_config)
    constrained = excluded_factors(exclusions)
    size = math.prod(len(factors[factor]) for factor in constrained)
    if size > MAX_COMBINATIONS:
        raise ValueError(f'"exclude" names factors {constrained}, which span {size} combinations; the most it can is '
                         f'{MAX_COMBINATIONS}. Name fewer factors in exclusions, or fewer levels.')
    probabilities = {factor: base_probabilities(levels) for factor, levels in factors.items()}
    combinations, _ = allowed_combinations(probabilities, constrained, exclusions)
    if not combinations:
        raise ValueError('Adaptive builder "exclude" leaves no combination to build.')
    inner = inner_builder(builder_config)
    if BUILDER_ARMS in declared(inner):
        raise ValueError('An adaptive builder wraps an ordinary builder, not another adaptive builder.')
    # A placeholder directory without a master configuration: what matters here is the *dir key a *path key adds.
    directory = (master_config or {}).get('master_directory') or ''
    base = set(resolve_directory_keys(dict(builder_config.get('base') or {}), directory))
    provided = {factor: {level: set(resolve_directory_keys(dict(settings['settings']), directory))
                         for level, settings in levels.items()} for factor, levels in factors.items()}
    # A key every combination sets: the base or the ID and context set it, or every level of some factor does.
    available = {*ID_KEYS, *CONTEXT_KEYS, *base, *(key for levels in provided.values()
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
            raise ValueError(f'Adaptive builder {_describe(lacking)}: {builder_config["builder"]} needs {unset}. '
                             'Supply the missing settings in the base or in the indicated choices.')
    if getattr(getattr(inner, 'func', inner), 'validate_config', None) is not None:
        independent = sorted(set(factors) - set(constrained))
        size = len(combinations) * math.prod(len(factors[name]) for name in independent)
        if size > MAX_COMBINATIONS:
            raise ValueError(f"builder {builder_config['builder']!r} would check {size} allowed combinations. "
                             f"Reduce the number of arms or levels to allow at most {MAX_COMBINATIONS}.")
        for combination in combinations:
            for levels in itertools.product(*(sorted(factors[name]) for name in independent)):
                drawn = dict(zip(constrained, combination))
                drawn.update(zip(independent, levels))
                config = merged_config(builder_config, drawn, factors, directory)
                try:
                    validate_task_config(inner, config, master_config)
                except ValueError as exc:
                    raise ValueError(f'Adaptive builder {_describe(drawn)} failed validation. {exc}') from exc


@alf_task('builder', declares=(BUILDER_ARMS,), validate_config=validate_adaptive_builder_config,
          wrapped_settings=wrapped_settings)
def adaptive_builder_task(moleculeid=None, moleculeids=None, builder_config=None, builder_arm_probabilities=None,
                          master_directory=None, current_model_id=None, h5_path=None, current_h5_id=0,
                          earlier_molecule_ids=0):
    """Build each molecule ID with the arm, or the level of every factor, it draws, through the wrapped builder.

    ``builder_arm_probabilities`` comes from the coordinator's status; without it, the weights apply. An error in the
    wrapped builder costs only the structures of that call, and is raised when no other call built any.
    """
    plural = moleculeids is not None
    ids = list(moleculeids) if plural else [moleculeid]
    factors = factor_settings(builder_config)
    draw = current_draw(builder_config, builder_arm_probabilities)
    inner = inner_builder(builder_config)
    function = getattr(inner, 'func', inner)
    batches = builds_batches(inner)
    context = dict(master_directory=master_directory, current_model_id=current_model_id, h5_path=h5_path,
                   current_h5_id=current_h5_id, earlier_molecule_ids=earlier_molecule_ids)
    groups = {}
    for identifier in ids:
        drawn, probability = draw(identifier)
        groups.setdefault(tuple(sorted(drawn.items())), (probability, []))[1].append(identifier)
    built, failure = {}, None
    for key in sorted(groups):
        probability, members = groups[key]
        drawn = dict(key)
        config = merged_config(builder_config, drawn, factors, master_directory)
        calls = [members] if batches else [[identifier] for identifier in members]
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
            for structure in builder_outputs(output, builder_config['builder']):
                identifier = structure.get_moleculeid()
                if identifier not in requested or identifier in built:
                    raise ValueError(f"builder {builder_config['builder']!r} returned an unexpected or duplicate "
                                     f"ID {identifier!r}. Keep the requested molecule IDs.")
                structure.update_metadata({'builder_arm': recorded_arm(drawn),
                                           'builder_arm_probability': probability})
                built[identifier] = structure
    if failure is not None and not built:
        raise failure
    # Grouping by choices must not reorder the coordinator's inputs to the sampler.
    structures = [built[identifier] for identifier in ids if identifier in built]
    return structures if plural or not structures else structures[0]
