"""Start new trajectories from frames that sampling already sent to QM.

``revisit_builder_task`` returns one such frame per molecule ID. When ALF promotes a model, the coordinator
lists recent saved frames that more than half of the ensemble members trained on
(:mod:`alframework.tools.revisit_frames`).
Use the task as a recipe of
:func:`alframework.builders.adaptive_builder.adaptive_builder_task` alongside a recipe that can build new
structures before any sampled frames are available.

With ``prefer_uncertain``, the probability of drawing a frame is proportional to its rank by ``ranking_score``
at selection. A unique highest score among *N* frames has probability 2 / (*N* + 1). Ties share their mean rank.

The same ID, ``seed`` and model give the same structure. Each records ``revisit_source`` (the frame's molecule ID),
``revisit_score`` and ``revisit_depth``, the number of sampled frames between it and a structure another builder made.
"""

import copy

import numpy as np

from alframework.builders.rng import builder_rng, builder_seed
from alframework.tools.config import finite_float
from alframework.tools.molecules import MoleculesObject
from alframework.tools.revisit_frames import (DEFAULT_RECENT_ROUNDS, REVISIT_FRAMES, published_frames, read_frame,
                                              recent_rounds)
from alframework.tools.tasks import alf_task

#: Every setting, with its default. ``shake`` is the standard deviation of each coordinate's displacement, in Å.
DEFAULTS = {'prefer_uncertain': True, 'recent_rounds': DEFAULT_RECENT_ROUNDS, 'shake': 0.0, 'seed': 0}


def validate_revisit_builder_config(builder_config, master_config=None):
    """Check the settings and refuse unknown ones."""
    unknown = set(builder_config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown revisit builder settings {sorted(unknown)}; it takes {list(DEFAULTS)}.')
    prefer = builder_config.get('prefer_uncertain', True)
    if not isinstance(prefer, bool):
        raise ValueError(f'prefer_uncertain must be true or false; received {prefer!r}.')
    recent_rounds(builder_config)
    finite_float(builder_config.get('shake', 0.0), 'shake', minimum=0, unit='Å')
    builder_seed(builder_config)


def draw_weights(scores, prefer_uncertain=True):
    """Each frame's chance of being drawn. By rank, equal scores share their mean rank, and a frame without a score
    (``None``) ranks below every scored one."""
    if not prefer_uncertain:
        return np.full(len(scores), 1 / len(scores))
    scores = np.array([-np.inf if score is None else score for score in scores], dtype=float)
    ordered = np.sort(scores)
    ranks = (np.searchsorted(ordered, scores, side='left') + np.searchsorted(ordered, scores, side='right') + 1) / 2
    return ranks / ranks.sum()


@alf_task('builder', declares=(REVISIT_FRAMES,), validate_config=validate_revisit_builder_config)
def revisit_builder_task(moleculeids, builder_config, status_path, current_model_id):
    """Return a recently labeled frame for each molecule ID (see the module description).

    Args:
        moleculeids (list): The IDs to build.
        builder_config (dict): ``prefer_uncertain`` (default true), ``recent_rounds`` (the number of recent label
            shards, default 2), ``shake`` (standard deviation of each displacement in Å, default 0) and
            ``seed`` (default 0). Displacements respect the constraints on the atoms.
        status_path (str): The run's status file; the frames are beside it.
        current_model_id (int): The model whose training rows determine which frames are eligible.
    """
    frames = published_frames(status_path, current_model_id, recent_rounds(builder_config))
    if not frames:
        raise ValueError(f'No saved frame in the last {recent_rounds(builder_config)} shards is in the training '
                         f'splits of more than half of the members of model {current_model_id:04d}. Use another '
                         'recipe until one qualifies.')
    weights = draw_weights([frame['score'] for frame in frames], builder_config.get('prefer_uncertain', True))
    structures = []
    for moleculeid in moleculeids:
        rng = builder_rng(builder_config, moleculeid)
        frame = frames[rng.choice(len(frames), p=weights)]
        atoms, metadata = read_frame(status_path, frame)
        atoms = atoms.copy()
        if builder_config.get('shake'):
            atoms.rattle(builder_config['shake'], rng=rng)  # ASE keeps constrained atoms where they are.
        structure = MoleculesObject(atoms, moleculeid)
        structure.update_metadata({**copy.deepcopy(metadata), 'revisit_source': frame['id'],
                                   'revisit_score': frame['score'],
                                   'revisit_depth': metadata.get('revisit_depth', 0) + 1})
        structures.append(structure)
    return structures
