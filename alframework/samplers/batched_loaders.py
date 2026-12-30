"""What the coordinator knows about a ``batched_calculator`` loader from its dotted path.

A loader can need an ML stack that only the workers have. ALF's own loaders are listed here by whether the coordinator
can import them, so the samplers, acquisition and the bias checks validate a configuration by the same rules.
"""

from alframework.tools.capabilities import supports
from alframework.tools.config import load_module_from_string

#: ALF modules whose loaders the coordinator can inspect without importing the worker's ML stack.
_LOADER_MODULES = (
    'alframework.ml_interfaces.hippynn',
    'alframework.ml_interfaces.hippynn.interface',
    'alframework.ml_interfaces.hippynn_interface',
    'alframework.ml_interfaces.hippynn.ntk_basis',
    'alframework.ml_interfaces.fine_tuning.mace',
    'alframework.ml_interfaces.fine_tuning.uma',
)
LOCAL_NOVELTY = 'alframework.samplers.local_novelty.load_local_novelty_batched'
EXCITED_NTK = 'alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk'
WORKER_NTK_LOADERS = ('alframework.ml_interfaces.ntk.mace.load_mace_ntk',
                      'alframework.ml_interfaces.ntk.uma.load_uma_ntk')
GROUND_STATE_NTK_LOADERS = (*WORKER_NTK_LOADERS,
                            'alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk')
#: Required options of the loaders that import PyTorch at module scope. The coordinator checks these and misplaced
#: options without importing the loader.
WORKER_LOADER_REQUIRED = {
    LOCAL_NOVELTY: ('base_loader', 'reference_path'),
    EXCITED_NTK: ('properties_list',),
    **dict.fromkeys(WORKER_NTK_LOADERS, ()),
}


def supports_ensemble_curvature(path):
    """Whether a loader the coordinator can inspect reports ensemble Hessian uncertainty."""
    return (isinstance(path, str) and path.rpartition('.')[0] in _LOADER_MODULES
            and supports(load_module_from_string(path), 'ensemble_curvature'))


def external_loader(path):
    """Whether a loader isn't one of ALF's. It has its own settings and signals, and may exist only on the worker."""
    return (isinstance(path, str) and path not in WORKER_LOADER_REQUIRED
            and path.rpartition('.')[0] not in _LOADER_MODULES)
