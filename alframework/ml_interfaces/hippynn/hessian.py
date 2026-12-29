"""Train HIPPYNN on Hessian labels, as products along directions, with HIPPYNN's Hessian-vector-product nodes.

The shards hold one of the two forms of :mod:`alframework.qm_interfaces.hessian_labels`:

- **projected** (``hvp_key`` and ``hvp_probe_key``): k stored products H·v_j and their probes, ``[frames, atoms, k,
  3]``. The model's product along each stored probe, by autograd of its forces, is compared with the label
  (Projected Hessian Learning's fixed scheme, arXiv 2603.04523).
- **full** (``hessian_key``): ``[frames, atoms, 3, atoms, 3]``. Each batch draws ``hessian_random_probes`` random
  directions per frame and compares the products of the predicted and stored Hessians along those directions.
  Both forms use unnormalized Gaussian probes so the same loss weights apply at any atom count.

The loss adds ``hvp_mae_loss_weight`` times the mean absolute error and ``hvp_rmse_loss_weight`` times the root mean
squared error of the products, both averaged over the directions, in the force units per length. Padded atoms
don't count.
"""

from alframework.ml_interfaces.hippynn import compat
from alframework.tools.config import finite_float, integer

#: Defaults for a new Hessian loss.
DEFAULTS = dict(hessian_key=None, hvp_key=None, hvp_probe_key=None, hessian_random_probes=1,
                hvp_mae_loss_weight=0.1, hvp_rmse_loss_weight=0.1)
#: Weights a checkpoint fixes when it first trains on Hessians.
WEIGHT_KEYS = ('hvp_mae_loss_weight', 'hvp_rmse_loss_weight')


def hessian_training(settings):
    """The validated Hessian training settings, or ``None`` when ``settings`` names no Hessian label.

    Omitted weights stay ``None`` until a new loss adopts the defaults or a checkpoint supplies its own weights.
    Raises ``ImportError`` when the installed HIPPYNN can't train on Hessians.
    """
    merged = {**DEFAULTS, **{key: settings[key] for key in DEFAULTS if settings.get(key) is not None}}
    full, product, probe = merged['hessian_key'], merged['hvp_key'], merged['hvp_probe_key']
    if full is None and product is None and probe is None:
        return None
    if full is not None and (product is not None or probe is not None):
        raise ValueError('Train on one Hessian form: hessian_key, or hvp_key with hvp_probe_key.')
    if full is None and (product is None or probe is None):
        raise ValueError('Projected Hessian training needs both hvp_key and hvp_probe_key.')
    if any(not isinstance(key, str) or not key.strip() for key in (full, product, probe) if key is not None):
        raise ValueError('Hessian dataset names must be nonempty strings.')
    if product and product == probe:
        raise ValueError('hvp_key and hvp_probe_key must name distinct datasets.')
    if not settings.get('force_key'):
        raise ValueError('Hessian training needs force_key: its products are derivatives of the model forces.')
    merged['hessian_random_probes'] = integer(merged['hessian_random_probes'], 'hessian_random_probes', minimum=1)
    for key in WEIGHT_KEYS:
        merged[key] = finite_float(settings[key], key, minimum=0) if settings.get(key) is not None else None
    if merged['hvp_mae_loss_weight'] == merged['hvp_rmse_loss_weight'] == 0:
        raise ValueError('hvp_mae_loss_weight and hvp_rmse_loss_weight are both zero. Set at least one positive '
                         'weight or remove the Hessian dataset keys to train without Hessian labels.')
    compat.hessian_nodes()
    return dict(merged, form='full' if full else 'projected')


def target_keys(training):
    """The shard datasets the Hessian loss reads, for unit checks and key lists."""
    if training is None:
        return ()
    if training['form'] == 'full':
        return (training['hessian_key'],)
    return training['hvp_key'], training['hvp_probe_key']


def target_axes(training):
    """Atom axes of the configured datasets, including for imported shards without a property schema."""
    from alframework.tools.label_arrays import PROPERTY_ATOM_AXES
    if training is None:
        return {}
    scope = 'atomic_matrix' if training['form'] == 'full' else 'atomic'
    return dict.fromkeys(target_keys(training), PROPERTY_ATOM_AXES[scope])


def _check_roles(training, properties, source, count=None):
    """Products and probes have identical shapes, so compare their declared roles."""
    if properties is None:
        return
    for role, key in (('hessian', 'hessian_key'), ('hvp', 'hvp_key'), ('hvp_probes', 'hvp_probe_key')):
        dataset = training[key]
        if dataset is not None and role not in properties:
            raise ValueError(f"{source}: properties_list stores no {role!r}, which {key} = {dataset!r} trains on. "
                             "Every frame needs a Hessian label.")
        if dataset is not None and properties[role][0] != dataset:
            raise ValueError(f"{source}: {key} = {dataset!r} must name the dataset stored for "
                             f"properties_list[{role!r}], got {properties[role]!r}.")
    if training['form'] == 'projected':
        # Without a QM configuration the shards determine the count, but there is always a first direction.
        _check_projected_columns(training, {spec[0] for spec in properties.values()}, count or 1, source)


def _units(training):
    from alframework.tools.label_hdf5 import EV_PER_ANGSTROM
    allowed = {unit + power for unit in EV_PER_ANGSTROM for power in ('^2', '2', '**2', '²')}
    rules = {training['hessian_key'] or training['hvp_key']: (allowed, 'eV/Å²')}
    if training['hvp_probe_key']:
        rules[training['hvp_probe_key']] = ({'1', 'dimensionless', 'unitless'}, 'dimensionless')
    return rules


def validate_targets(settings, master, test_dir=None):
    """Check the configured columns, units and any available data before launching a training round."""
    from alframework.tools.label_hdf5 import discover_label_shards
    training = hessian_training(settings)
    if training is None:
        return None, None
    master = master or {}
    planned = (master.get('hessian_probes') or {}).get('count') if training['form'] == 'projected' else None
    _check_roles(training, master.get('properties_list'), 'master configuration', planned)
    for key, (allowed, unit) in _units(training).items():
        declared = (master.get('label_units') or {}).get(key)
        if declared is not None and str(declared).lower().replace(' ', '') not in allowed:
            raise ValueError(f'label_units[{key!r}] is {declared!r}, expected {unit}.')
    files = discover_label_shards(master['h5_dir']) if master.get('h5_dir') else []
    stored = check_shards(training, files, test_dir, settings.get('coordinates_key', 'coordinates'))
    if planned is not None and stored is not None and stored != planned:
        raise ValueError(f'QM_config.hessian_probes.count is {planned}, but the training or test labels have '
                         f'{stored} probes. Use the same count for every frame.')
    return training, stored if stored is not None else planned


def check_shards(training, files, test_dir=None, coordinates_key='coordinates'):
    """Validate Hessian datasets in training and test shards and return their common projected probe count."""
    import json
    import h5py
    from alframework.tools.h5_parallel import _structure_groups
    from alframework.tools.label_hdf5 import PROPERTY_SCHEMA, discover_label_shards, validate_training_units

    if training is None:
        return None
    files = list(files) + (discover_label_shards(test_dir) if test_dir else [])
    validate_training_units(files, target_keys(training), _units(training))
    counts = set()
    for file in files:
        with h5py.File(file, 'r') as handle:
            if PROPERTY_SCHEMA in handle.attrs:
                _check_roles(training, json.loads(handle.attrs[PROPERTY_SCHEMA]), file)
            for _, group in _structure_groups(handle, group_keys={coordinates_key}):
                frames, atoms, _ = group[coordinates_key].shape
                for key in target_keys(training):
                    if key not in group:
                        raise ValueError(f'{file}:{group.name} is missing Hessian dataset {key!r}.')
                    dataset = group[key]
                    if dataset.dtype.kind not in 'iuf':
                        raise ValueError(f'{file}:{group.name}/{key} must contain real numeric values. '
                                         f'Received dtype {dataset.dtype}.')
                    shape = dataset.shape
                    if training['form'] == 'full':
                        if shape != (frames, atoms, 3, atoms, 3):
                            raise ValueError(f'{file}:{group.name}/{key} has invalid Hessian shape {shape}.')
                    else:
                        if len(shape) != 4 or shape[:2] != (frames, atoms) or shape[2] < 1 or shape[3] != 3:
                            raise ValueError(f'{file}:{group.name}/{key} has invalid projected shape {shape}.')
                        counts.add(shape[2])
                if training['form'] == 'projected':
                    count = group[training['hvp_key']].shape[2]
                    _check_projected_columns(training, set(group), count, f'{file}:{group.name}')
    if len(counts) > 1:
        raise ValueError(f'Hessian products and probes need one probe count across all shards, got {sorted(counts)}.')
    return next(iter(counts), None)


def _force_inputs(model, force_key):
    """Find the two graph nodes needed to differentiate the source model's forces."""
    from hippynn.graphs.nodes.inputs import PositionsNode

    forces = [node for node in model.nodes_to_compute if getattr(node, 'db_name', None) == force_key]
    positions = [node for node in model.input_nodes if isinstance(node, PositionsNode)]
    if len(forces) != 1 or len(positions) != 1:
        raise ValueError(f'Hessian fine-tuning needs the model to predict fine_tune.force_key = {force_key!r} '
                         'from one positions input. Use a checkpoint trained on forces.')
    return forces[0], positions[0]


def check_checkpoint(modules, training, count, *, force_key=None):
    """Check the columns, directions and loss weights fixed by an existing HVP graph before fine-tuning."""
    if 'HVPMAE' not in modules.evaluator.loss_names:
        if training is not None and force_key is not None:
            _force_inputs(modules.model, force_key)
        return
    if training is None:
        raise ValueError('This checkpoint has a Hessian loss. Supply its hessian_key or hvp_key and hvp_probe_key.')
    from hippynn.graphs import get_subgraph
    hvp_node, vector_node, _ = compat.hessian_nodes()
    nodes = get_subgraph(modules.model.nodes_to_compute)
    actual = sum(isinstance(node, hvp_node) for node in nodes)
    info = modules.evaluator.db_info
    if training['form'] == 'full':
        matches = training['hessian_key'] in info['inputs'] and training['hessian_random_probes'] == actual
    else:
        if count is not None and count != actual:
            raise ValueError(f'Checkpoint Hessian loss uses {actual} probes, but the projected label probe count '
                             f'is {count}. Match QM_config.hessian_probes.count and the stored labels to the '
                             'checkpoint or use a checkpoint without a Hessian loss.')
        matches = all(
            column(training['hvp_probe_key'], i) in info['inputs'] and column(training['hvp_key'], i) in info['targets']
            for i in range(actual))
    if not actual or not matches:
        raise ValueError(f"Checkpoint Hessian loss uses {actual} probes, inputs {info['inputs']} and targets "
                         f"{info['targets']}. Match its form, keys and probe count or use a source without that loss.")
    recover = 'Start from a checkpoint without a Hessian loss or retrain with the current ALF Hessian loss.'
    if training['form'] == 'full':
        from alframework.ml_interfaces.hippynn.hessian_directions import GaussianDirections

        vectors = [node for node in nodes if isinstance(node, vector_node)]
        if len(vectors) != actual or any(not isinstance(node.torch_module, GaussianDirections) for node in vectors):
            raise ValueError(f"Checkpoint for fine_tune.hessian_key = {training['hessian_key']!r} lacks Gaussian "
                             f"directions with unit variance per component. {recover}")
    # Older loss graphs omit this record and differentiate sqrt(MSE) at zero. Reusing one can produce NaN gradients.
    recorded = [node._alf_hvp_weights for node in get_subgraph(modules.loss.nodes_to_compute)
                if hasattr(node, '_alf_hvp_weights')]
    if len(recorded) != 1 or not isinstance(recorded[0], dict) or set(recorded[0]) != set(WEIGHT_KEYS):
        raise ValueError(f'Cannot verify the Hessian loss weights in this checkpoint. {recover}')
    for key, weight in recorded[0].items():
        if training[key] is not None and training[key] != weight:
            raise ValueError(f'fine_tune.{key} = {training[key]!r} differs from the checkpoint value '
                             f'{weight!r}. Omit this setting to inherit the weight or start from a '
                             'checkpoint without a Hessian loss.')


def column(key, index):
    return f'{key}_{index}'


def _check_projected_columns(training, names, count, source):
    """Reject collisions before splitting products and probes into the checkpoint's per-direction columns."""
    for key in ('hvp_key', 'hvp_probe_key'):
        for index in range(count):
            name = column(training[key], index)
            if name in names:
                raise ValueError(f"{source}: {key} = {training[key]!r} generates {name!r}, which is already a dataset. "
                                 "Choose distinct dataset names for the stored labels and projected columns.")


def prepare_arrays(arrays, training, count, *, dtype=None):
    """Split ``[frames, atoms, k, 3]`` products and probes into k columns of ``[frames, atoms, 3]``, or flatten a full
    Hessian to ``[frames, 3N, 3N]``, which keeps padded atoms at the end of both axes. With ``dtype``, match
    the training precision before checking values. Otherwise preserve the input precision."""
    if training is None:
        return
    from alframework.tools.label_validation import (validate_hessian_matrix, validate_hessian_probes,
                                                    validate_hessian_values)

    # Check values on the loaded CPU tensors. Header validation alone misses float32 overflow, and
    # scanning each shard again at preflight would read all the labels twice.
    if dtype is not None:
        for key in target_keys(training):
            values = arrays[key]
            # Never discard an imaginary component before the real-valued label checks.
            if values.dtype != dtype and values.numpy().dtype.kind in 'iuf':
                arrays[key] = values.to(dtype)
    if training['form'] == 'full':
        key = training['hessian_key']
        hessian = arrays[key]
        if hessian.ndim != 5 or hessian.shape[2:] != (3, hessian.shape[1], 3):
            raise ValueError(f'Invalid full Hessian shape {hessian.shape}.')
        matrix = hessian.reshape(len(hessian), 3 * hessian.shape[1], 3 * hessian.shape[1])
        validate_hessian_matrix(matrix.numpy(), key)
        arrays[key] = matrix
        return
    _check_projected_columns(training, arrays, count, 'Training data')
    for key in (training['hvp_key'], training['hvp_probe_key']):
        values = arrays[key]
        if values.ndim != 4 or values.shape[-1] != 3:
            raise ValueError(f'Invalid projected Hessian shape {values.shape} for {key!r}.')
        if values.shape[2] != count:
            raise ValueError(f'{key!r} holds {values.shape[2]} probes per frame, not {count}.')
        if key == training['hvp_probe_key']:
            validate_hessian_probes(values.numpy().swapaxes(1, 2), key)
        else:
            validate_hessian_values(values.numpy(), key)
    for key in (training['hvp_key'], training['hvp_probe_key']):
        values = arrays.pop(key)
        for index in range(count):
            arrays[column(key, index)] = values[:, :, index, :].contiguous()


def _mean_errors(*errors):
    """Average the scalar errors of all directions on the training device."""
    import torch
    return torch.stack(errors).mean()


def _probe_mean(name, errors):
    """Use one reduction node. A chain of additions makes HIPPYNN's validation graph copy and checkpoint
    serialization recurse more deeply with each additional probe.
    """
    from hippynn.graphs import IdxType
    from hippynn.graphs.nodes.base import SingleNode
    from hippynn.layers.algebra import LambdaModule

    node = SingleNode(name, tuple(errors), module=LambdaModule(_mean_errors))
    node.index_state = IdxType.Scalar
    return node


def loss_terms(force, positions, training, count):
    """The Hessian loss and its validation losses, ``(loss, {name: node})``, built on the model's force and
    positions nodes; ``count`` is the stored probes per frame (projected form)."""
    from hippynn.graphs import IdxType
    from hippynn.graphs.nodes.inputs import InputNode
    from hippynn.graphs.nodes.loss import WeightedMAELoss, WeightedMSELoss
    from alframework.ml_interfaces.hippynn.interface import root_of_mse

    HVPNode, HVPVectorNode, TrueHVPNode = compat.hessian_nodes()
    pairs = []
    if training['form'] == 'full':
        from alframework.ml_interfaces.hippynn.hessian_directions import GaussianDirections

        hessian = InputNode('hessian_label', db_name=training['hessian_key'], index_state=IdxType.Molecules)
        for index in range(training['hessian_random_probes']):
            vector = HVPVectorNode(f'hvp_vector_{index}', (positions,), module=GaussianDirections())
            product = HVPNode(f'node_hvp_{index}', (force, positions, vector))
            pairs.append((product, TrueHVPNode(f'true_hvp_{index}', (hessian, vector)).pred))
    else:
        for index in range(count):
            probe = InputNode(f'hvp_probe_{index}', db_name=column(training['hvp_probe_key'], index),
                              index_state=IdxType.MolAtom)
            label = InputNode(f'hvp_label_{index}', db_name=column(training['hvp_key'], index),
                              index_state=IdxType.MolAtom)
            pairs.append((HVPNode(f'node_hvp_{index}', (force, positions, probe)), label.true))
    mae = _probe_mean('HVPMAE', (WeightedMAELoss(product.hvp.pred, target, product.mask.pred)
                                 for product, target in pairs))
    rmse = _probe_mean('HVPRMSE', (root_of_mse(WeightedMSELoss(product.hvp.pred, target, product.mask.pred))
                                   for product, target in pairs))
    weights = {key: DEFAULTS[key] if training[key] is None else training[key] for key in WEIGHT_KEYS}
    terms = {'hvp_mae_loss_weight': mae, 'hvp_rmse_loss_weight': rmse}
    loss = sum(weight * terms[key] for key, weight in weights.items() if weight)
    # HIPPYNN saves the loss graph with the checkpoint, including the weights a subsequent fine-tune inherits.
    loss._alf_hvp_weights = weights
    return loss, {'HVPMAE': mae, 'HVPRMSE': rmse}


def with_hessian_losses(training_modules, training, count, force_key):
    """A checkpoint's training modules with the Hessian loss added to its own, and ``db_info``, for fine-tuning.

    The model's force output (``force_key``) and positions input carry the new terms. A checkpoint already trained
    on Hessians keeps its losses as they are.
    """
    from hippynn.experiment.assembly import assemble_for_training

    evaluator = training_modules.evaluator
    if 'HVPMAE' in evaluator.loss_names:
        check_checkpoint(training_modules, training, count)
        return training_modules, evaluator.db_info
    model = training_modules.model
    force, positions = _force_inputs(model, force_key)
    term, validation = loss_terms(force, positions, training, count)
    [train_loss] = training_modules.loss.nodes_to_compute
    losses = dict(zip(evaluator.loss_names, _on_model(evaluator.loss.nodes_to_compute, model), strict=True))
    losses.update(validation)
    # ALF checkpoints use Loss-Error for early stopping. Keep both totals consistent with scratch training.
    for name in ('Loss-Error', 'Loss'):
        if name in losses:
            losses[name] = losses[name] + term
    return assemble_for_training(train_loss + term, losses, plot_maker=evaluator.plot_maker)


def _on_model(validation_losses, model):
    """The validation losses, read from ``model``'s own nodes.

    HIPPYNN assembles validation losses on a deep copy of the graph, so a checkpoint's validation losses read
    copies of its model nodes. Each copied prediction or target input is replaced by the model node's own, so that
    assembling again gives one model.
    """
    from hippynn.graphs import get_subgraph
    from hippynn.graphs.gops import replace_node
    from hippynn.graphs.nodes.base.base import LossPredNode, LossTrueNode

    read = [node for node in get_subgraph(validation_losses) if isinstance(node, (LossPredNode, LossTrueNode))]
    originals = _originals([node.origin_node for node in read], model)
    for node in read:
        original = originals.get(node.origin_node)
        if original is None:
            raise ValueError(f'Cannot find the model node {node.origin_node.name!r} that a validation loss reads.')
        replace_node(node, original.pred if isinstance(node, LossPredNode) else original.true)
    return validation_losses


def _originals(copies, model):
    """``{copied node: model node}`` for the graph that gives ``copies``.

    A name that one model node has identifies it. A model with charges has two networks named ``HIPNN``, and names
    such as that of a network's L2 norm repeat with them. Those are identified by the nodes around them: a network
    by the uniquely named node that reads it, then its norm by the network.
    """
    from hippynn.graphs import get_subgraph

    named = {}
    for node in get_subgraph(model.nodes_to_compute):
        named.setdefault(node.name, []).append(node)
    copied = get_subgraph(copies)
    originals = {node: named[node.name][0] for node in copied if len(named.get(node.name, ())) == 1}
    pending = list(originals)
    while pending:
        node = pending.pop()
        for parent, original in zip(node.parents, originals[node].parents, strict=True):
            if parent not in originals:
                originals[parent] = original
                pending.append(parent)
    for node in copied:
        if node not in originals and all(parent in originals for parent in node.parents):
            parents = [originals[parent] for parent in node.parents]
            matches = [match for match in named.get(node.name, ()) if list(match.parents) == parents]
            if len(matches) == 1:
                originals[node] = matches[0]
    return originals
