"""Names that differ between hippynn versions ALF supports.

hippynn renamed ``hippynn.experiment.serialization`` to ``hippynn.experiment.checkpoints`` (hippynn #206,
November 2026) without keeping the old name, so ALF looks up whichever one the installed hippynn has.
It also renamed a graph's ``node_from_name`` to ``unique_node_from_name`` and an energy target's
``mol_energy`` to ``system_energy``, keeping the old names with a deprecation warning; release 0.1.3 has
only the old ones. Its Coulomb screening layers moved from the module ``hippynn.layers.physics`` to the package's
``coulomb`` submodule, and the package doesn't re-export all of them. Its ``StrainInducer`` node moved from
``hippynn.graphs.nodes.misc`` to ``hippynn.graphs.nodes.physics``, beside ``StressForceNode``. Its
``set_custom_kernels`` takes a kernel package rather than an implementation (hippynn #217, December 2026), and
a setting per kernel family chooses one implementation of that family.
"""
from contextlib import contextmanager
from functools import lru_cache
import importlib
import threading
import warnings

CHECKPOINT_MODULES = ('hippynn.experiment.checkpoints', 'hippynn.experiment.serialization')

#: ``hippynn.custom_kernels`` globals that hold the selected kernels; versions before #217 have only the first four.
KERNEL_GLOBALS = ('CUSTOM_KERNELS_ACTIVE', 'envsum', 'sensesum', 'featsum', 'tensor_envsum', 'mixmsg', 'angsum',
                  'indexmul', 'hop_invariants', 'interaction_sum')
# HIPPYNN selects kernels for the whole process. NTK scoring can nest kernel contexts.
kernel_lock = threading.RLock()
#: The plain-PyTorch implementation of each kernel family, by the hippynn setting that selects it (hippynn #217).
PLAIN_PYTORCH_SETTINGS = {'USE_ENV_KERNELS': '_pytorch_raw', 'USE_TENSOR_ENV_KERNELS': 'pytorch',
                          'USE_PREMIX_KERNELS': 'pytorch', 'USE_INDEXMUL_KERNELS': 'pytorch',
                          'USE_POLYNOMIAL_KERNELS': 'pytorch'}


def node_from_name(graph, name):
    """The node of ``graph`` named ``name``, with whichever method the installed hippynn has."""
    find = getattr(graph, 'unique_node_from_name', None)
    return find(name) if find is not None else graph.node_from_name(name)


def system_energy(energy_target):
    """An energy target's system energy node: ``system_energy``, or ``mol_energy`` in older hippynn."""
    kind = type(energy_target)
    outputs = getattr(kind, 'output_names', None) or getattr(kind, '_output_names', ())  # 0.1.3: _output_names
    return energy_target.system_energy if 'system_energy' in outputs else energy_target.mol_energy


def checkpoints():
    """Return hippynn's checkpoint module (``load_checkpoint``, ``load_saved_tensors``, ``create_state``, ...).

    Only the module's own absence moves on to the older name; any other import error, such as a missing
    dependency inside it or no hippynn at all, is raised as it is.
    """
    for name in CHECKPOINT_MODULES:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
    raise ModuleNotFoundError(f'hippynn provides none of {", ".join(CHECKPOINT_MODULES)}', name=CHECKPOINT_MODULES[0])


def coulomb_screenings():
    """HIPPYNN's ``LocalDampingCosine``, ``CombineScreenings`` and ``WolfScreening`` layers, wherever the installed
    hippynn has them."""
    physics = importlib.import_module('hippynn.layers.physics')
    # hippynn 0.1.3 has a module with the layers in it; later releases, a package with them in its coulomb submodule.
    found = importlib.import_module('hippynn.layers.physics.coulomb') if hasattr(physics, '__path__') else physics
    return found.LocalDampingCosine, found.CombineScreenings, found.WolfScreening


def strain_inducer():
    """HIPPYNN's ``StrainInducer`` node class, from ``hippynn.graphs.nodes.physics`` or, in 0.1.3, ``.misc``."""
    physics = importlib.import_module('hippynn.graphs.nodes.physics')
    found = getattr(physics, 'StrainInducer', None)
    return found if found is not None else importlib.import_module('hippynn.graphs.nodes.misc').StrainInducer


def _sensitivity_inputs(layer, args):
    """Supply the second argument of forward(distflat, warn_low_distances=None)."""
    return (*args, layer._alf_warn_low_distances)


def set_distance_warning(member, enabled):
    """Pass an explicit warning preference to the standard layers of one privately loaded model."""
    from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule, InverseSensitivityModule

    for layer in member.modules():
        if type(layer) in (GaussianSensitivityModule, InverseSensitivityModule):
            # A different partial on each layer makes torch.compile retrace for every member.
            # Use the same positional hook everywhere and keep the preference on the layer.
            layer._alf_warn_low_distances = enabled
            layer.register_forward_pre_hook(_sensitivity_inputs)


@contextmanager
def _saved_kernels(names):
    from hippynn import custom_kernels
    with kernel_lock:
        saved = {name: getattr(custom_kernels, name) for name in names if hasattr(custom_kernels, name)}
        try:
            yield saved
        finally:
            for name, value in saved.items():
                setattr(custom_kernels, name, value)


@lru_cache(maxsize=32)
def _uncompiled(kernel):
    # Reuse the same callable across MD steps so that compiler guards on its identity still hold.
    import torch
    return torch.compiler.disable(kernel)


@contextmanager
def keep_kernels_uncompiled():
    """Leave hippynn functions that don't suit ``torch.compile`` out of it, so that it compiles the code around them.

    Before hippynn #217, the message-passing kernels' cache of sorted pairs compares tensors, which can't be compiled.
    In #217, automatic scheduling of ``interaction_sum`` can recompile as the number of pairs changes. Versions with
    a ``_pair_costs`` function choose the order from the layer shape while tracing, so the sum can stay compiled.
    The fused ``tensor_envsum`` of #217 supports compilation too. Restore every original function on exit.
    """
    from hippynn import custom_kernels
    names = ('envsum', 'sensesum', 'featsum')
    sums = getattr(custom_kernels, 'interaction_sums', None)
    if not callable(getattr(sums, '_pair_costs', None)):
        names += ('interaction_sum',)
    with _saved_kernels(names) as saved:
        for name, kernel in saved.items():
            setattr(custom_kernels, name, _uncompiled(kernel))
        yield


@contextmanager
def plain_pytorch_kernels():
    """Use HIPPYNN's plain-PyTorch kernels in a block, then restore the kernels selected before it.

    The plain-PyTorch message passing, ``_pytorch_raw``, supports ``torch.func`` and derivatives of any order,
    which NTK scoring needs. hippynn 0.1.3 selects it by name in ``set_custom_kernels``. Later hippynn takes only
    a package there, ``"pytorch"`` here, and reads each family's implementation from its setting, so the block
    sets those settings, every family to plain PyTorch, and restores them after the selection.
    """
    from hippynn import custom_kernels, settings

    with _saved_kernels(KERNEL_GLOBALS):
        family_settings = {name: getattr(settings, name) for name in PLAIN_PYTORCH_SETTINGS if hasattr(settings, name)}
        if family_settings:
            try:
                for name in family_settings:
                    setattr(settings, name, PLAIN_PYTORCH_SETTINGS[name])
                custom_kernels.set_custom_kernels('pytorch')
            finally:
                for name, value in family_settings.items():
                    setattr(settings, name, value)
        else:
            # hippynn 0.1.3 warns on every implementation it doesn't recommend; this one is chosen deliberately.
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Using non-standard custom kernel implementation')
                custom_kernels.set_custom_kernels('_pytorch_raw')
        yield
