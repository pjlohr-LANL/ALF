"""Pool scoring: choose stored structures to label by the current ensemble's disagreement, without dynamics.

``pool_scoring_task`` evaluates the current ensemble once on each structure it is given, usually frames the external
geometry builder reads from an existing label store, and applies ALF's acquisition to that frame as it is: the same
eligibility, ranking, named terms and ``distcut`` rule as MD sampling (:mod:`alframework.samplers.acquisition`). No
step is taken, so the frame sent to QM is the stored geometry.

- With ``acquisition.selection.mode`` ``first_trigger`` (the default), every frame over the cutoffs is labeled.
- With ``cohort_top_k``, the coordinator labels the ``k`` most uncertain of every ``cohort_size`` frames.

The coordinator skips stored frames already submitted to QM, including bootstrap frames
(:mod:`alframework.tools.pool_ledger`). The external geometry builder's ``"shuffled"`` order continues across
model generations. For example::

    "sampler_task": "alframework.samplers.pool_sampling.pool_scoring_task"

    {"ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble",
     "batching": {"batch_size": 64, "partial_policy": "timeout", "max_wait_seconds": 5.0},
     "Escut": 20, "Fscut": 0.3, "distcut": 0.7,
     "acquisition": {"selection": {"mode": "cohort_top_k", "cohort_size": 500, "k": 10}}}

The model is loaded and evaluated as the batched MLMD sampler does it: ``ase_calculator`` with the ASE engine, or
``batched_calculator`` with a packed engine (``driver.engine`` ``torchsim`` or ``alchemi``), which evaluates a task's
structures together.
"""


from alframework.ml_interfaces.ensemble_inference import atomic_uncertainty_batch, ensemble_statistics
from alframework.samplers.acquisition import (acquisition_settings, assess_frame, custom_terms, frame_id,
                                              require_members)
from alframework.samplers.batched_mlmd import (check_evaluator_state, cohort_candidate, trajectory_seed,
                                               validate_batched_calculator, worker_ensemble)
from alframework.samplers.engines.factory import engine_class as named_engine_class, make_engine
from alframework.tools.config import finite_float
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.pool_ledger import POOL_LEDGER
from alframework.tools.sampler_coordinator import (apply_driver_threads, driver_selection, driver_settings,
                                                 enabled_screens)
from alframework.tools.sizing import sizing_block
from alframework.tools.tasks import alf_task
from alframework.tools.velocities import seeded_rng

#: Contact and uncertainty flags stored with each scored structure.
FLAGS = ('Ecrit', 'Fcrit', 'Fmcrit', 'distcrit')
#: Details of the terms and cutoffs used for acquisition.
DECISION_KEYS = ('acquisition_trigger_flags', 'acquisition_cutoffs', 'acquisition_score_terms')


def validate_pool_scoring_config(sampler_config, master_config=None):
    """Refuse settings that need dynamics, or that pool scoring doesn't apply."""
    for key in ('Escut', 'Fscut', 'distcut'):
        if key in sampler_config:
            finite_float(sampler_config[key], key)
    settings = acquisition_settings(sampler_config)
    selection = settings['selection']
    if selection['mode'] == 'final_frame':
        raise ValueError("acquisition.selection.mode 'final_frame' has no final frame in pool scoring. "
                         "Use 'first_trigger' or 'cohort_top_k'.")
    if settings['trajectory_policy'] == 'continue':
        raise ValueError("acquisition.trajectory_policy 'continue' has nothing to continue here. Use 'stop'.")
    if selection.get('selector') == 'adaptive_ntk':
        raise ValueError("Pool scoring needs acquisition.selection.selector 'top_k' or 'fps'. Received 'adaptive_ntk'.")
    if 'force_atoms' in settings:
        raise ValueError(f"Score whole frames. Remove acquisition.force_atoms {settings['force_atoms']!r}.")
    if finite_float(sampler_config.get('min_time', 0), 'min_time') != 0:
        raise ValueError(f"Pool scoring takes no steps. Remove min_time {sampler_config['min_time']!r} or set it to 0.")
    mode = sampler_config.get('model_mode', 'ground_state')
    if mode != 'ground_state':
        raise ValueError(f"Use a ground-state model. Replace model_mode {mode!r} with 'ground_state'.")
    for key in ('dt', 'maxt', 'Ncheck', 'sampling_windows', 'velocity_initialization', 'initial_velocity_temperature_K',
                'gap_seeking', 'udd_bias_weight', 'MLMD_calculator_options', *enabled_screens(sampler_config)):
        if sampler_config.get(key) is not None:
            raise ValueError(f"Pool scoring takes no dynamics steps. Remove {key} {sampler_config[key]!r} "
                             "or use mlmd_trajectories_task.")
    ase, packed = sampler_config.get('ase_calculator'), sampler_config.get('batched_calculator')
    loader = packed if packed is not None else ase
    if not isinstance(loader, str) or '.' not in loader.strip('.'):
        raise ValueError(f"Pool scoring needs a dotted ase_calculator or batched_calculator name. Received {loader!r}.")
    options = sampler_config.get('batched_calculator_options')
    if options is not None and packed is None:
        raise ValueError(f"batched_calculator_options {options!r} requires batched_calculator. Remove the options.")
    if 'trajectories_per_sampler_task' in (sizing_block(master_config or {}) or {}):
        # The coordinator checks the batch width after master sizing supplies it.
        _, engine = driver_selection(sampler_config)
    else:
        engine = driver_settings(sampler_config)['engine']
    if hasattr(named_engine_class(engine), 'load_models'):
        raise ValueError(f"driver.engine {engine!r} loads its own models. Choose 'ase', 'torchsim' or 'alchemi' "
                         "to score a pool with an ensemble loader.")
    validate_batched_calculator(sampler_config, master_config)
    return settings


def score_structures(molecule_objects, models, sampler_config, engine_class=None, device=None):
    """Score each structure once with a loaded ensemble and record what acquisition decided.

    ``engine_class`` overrides the configured ``driver.engine`` (for tests). The engine works on copies, so the
    structures keep their atoms unchanged.

    Returns:
        (list): The inputs, updated in place. Each records ``trajectory_outcome`` (``eligible``, ``completed`` when
        under the cutoffs, ``rejected`` for ``distcut``, or ``failed``), the signals and ``step`` 0. Under
        ``first_trigger`` an eligible structure keeps its atoms and the others have none; under ``cohort_top_k``
        none keeps atoms, and an eligible one carries its frame in ``acquisition_candidates``.
    """
    settings = validate_pool_scoring_config(sampler_config)
    cohort = settings['selection']['mode'] == 'cohort_top_k'
    require_members(models, sampler_config)
    molecules = list(molecule_objects)
    if not molecules:
        return molecules
    for molecule in molecules:
        check_evaluator_state(molecule, models)
    apply_driver_threads(sampler_config)
    own_uncertainty = sorted({term['uncertainty'] for term in custom_terms(sampler_config).values()})
    atoms_list = [molecule.get_atoms().copy() for molecule in molecules]
    rngs = [seeded_rng(trajectory_seed(molecule.get_moleculeid(), sampler_config.get('random_seed')))
            for molecule in molecules]
    # The engine only evaluates, so its time step and temperatures are never used.
    engine_args = (atoms_list, models, 1.0, [0.0] * len(molecules), rngs, None)
    if engine_class is None:
        engine = make_engine(driver_settings(sampler_config)['engine'], *engine_args, device=device)
    else:
        engine = engine_class(*engine_args)
    try:
        for index, molecule in enumerate(molecules):
            _score_one(molecule, index, engine, settings, sampler_config, cohort, own_uncertainty)
    finally:
        close = getattr(engine, 'close', None)
        if close is not None:
            close()
    return molecules


def _score_one(molecule, index, engine, settings, sampler_config, cohort, own_uncertainty):
    moleculeid = molecule.get_moleculeid()
    record = dict(step=0, simulationtime=0.0, frame_id=frame_id(moleculeid, 0),
                  acquisition_strategy=settings['strategy'])
    try:
        observation = engine.observe(index)
        prediction = observation['prediction']
        signals = ensemble_statistics(prediction)[0]
        decision = assess_frame(signals, observation['min_distance'], 0.0, sampler_config, settings,
                                trajectory_id=moleculeid, step=0)
    except Exception as exc:
        record.update(trajectory_outcome='failed', sampling_error=f'{type(exc).__name__}: {exc}')
        if cohort:
            record['acquisition_candidates'] = []
        molecule.update_metadata(record)
        molecule.update_atoms(None)
        return
    outcome = decision['outcome'] if decision['outcome'] in ('eligible', 'rejected') else 'completed'
    diagnostics = {}
    if outcome == 'eligible' and prediction.get('atomic_uncertainty') is not None:
        [atomic] = atomic_uncertainty_batch(prediction['atomic_uncertainty'], [len(molecule)])
        if atomic:
            diagnostics['atomic_uncertainty'] = {name: values.copy() for name, values in atomic.items()}
    if cohort:
        # Built before the scores are added to the metadata, as MD cohorts build theirs.
        record['acquisition_candidates'] = [] if outcome != 'eligible' else [
            cohort_candidate(molecule, molecule.get_atoms(), 0, signals, decision, 0.0, diagnostics=diagnostics)]
    record.update(trajectory_outcome=outcome, distmin=float(observation['min_distance']), **signals,
                  **{key: decision[key] for key in FLAGS},
                  **{key: decision[key] for key in DECISION_KEYS if key in decision})
    own = {name: signals[name] for name in own_uncertainty if name in signals}
    if own:
        record['max_uncertainty'] = own
    if outcome == 'eligible' and not cohort:
        record.update(ranking_score=decision['ranking_score'], **diagnostics)
    molecule.update_metadata(record)
    if cohort or outcome != 'eligible':
        molecule.update_atoms(None)


@alf_task('sampler', declares=(POOL_LEDGER,), validate_config=validate_pool_scoring_config)
def pool_scoring_task(molecule_objects, sampler_config, model_path, current_model_id, gpus_per_node=None):
    """Score stored structures with the current ensemble, without dynamics.

    Args:
        molecule_objects (list): MoleculesObject instances to score, usually frames of an existing label store.
        sampler_config (dict): The model loader (``ase_calculator`` or ``batched_calculator``), ``driver``,
            ``batching``, ``acquisition``, the cutoffs it reads (``Escut``, ``Fscut``, or named terms) and
            ``distcut``, as for the batched MLMD sampler, and ``device``.
        model_path (str): Model path pattern from the master configuration.
        current_model_id (int): Model generation to score with.
        gpus_per_node (int): GPU assignment cap when worker visibility is unmasked.

    Returns:
        (list): One MoleculesObject per input (see :func:`score_structures`).
    """
    device = use_device(sampling_device(sampler_config, gpus_per_node))
    models = worker_ensemble(sampler_config, model_path.format(current_model_id) + '/', device)
    return score_structures(list(molecule_objects), models, sampler_config, device=device)
