"""Train HIPPYNN on Hessian labels, as products along directions, with HIPPYNN's Hessian-vector-product nodes.

The shards hold one of the two forms of :mod:`alframework.qm_interfaces.hessian_labels`:

- **projected** (``hvp_key`` and ``hvp_probe_key``): k stored products H·v_j and their probes, ``[frames, atoms, k,
  3]``. The model's product along each stored probe, by autograd of its forces, is compared with the label
  (Projected Hessian Learning's fixed scheme, arXiv 2603.04523).
- **full** (``hessian_key``): ``[frames, atoms, 3, atoms, 3]``. Each batch draws ``hessian_random_probes`` random
  unit directions per frame, and compares the model's products with the stored Hessian's, as in HIPPYNN's
  ``examples/hessian_training.py``.

The loss adds ``hvp_mae_loss_weight`` times the mean absolute error and ``hvp_rmse_loss_weight`` times the root mean
squared error of the products, both averaged over the directions, in the force units per length. Padded atoms
don't count.
"""

import math

from alframework.ml_interfaces.hippynn import compat

DEFAULTS = dict(hessian_key=None, hvp_key=None, hvp_probe_key=None, hessian_random_probes=1,
                hvp_mae_loss_weight=0.1, hvp_rmse_loss_weight=0.1)


def hessian_training(settings):
    """The validated Hessian training settings, or ``None`` when ``settings`` names no Hessian label.

    Raises ``ImportError`` when the installed HIPPYNN can't train on Hessians.
    """
    merged = {**DEFAULTS, **{key: settings[key] for key in DEFAULTS if settings.get(key) is not None}}
    full, product, probe = merged['hessian_key'], merged['hvp_key'], merged['hvp_probe_key']
    if not (full or product or probe):
        return None
    if full and (product or probe):
        raise ValueError('Train on one Hessian form: hessian_key, or hvp_key with hvp_probe_key.')
    if not full and not (product and probe):
        raise ValueError('Projected Hessian training needs both hvp_key and hvp_probe_key.')
    if not settings.get('force_key'):
        raise ValueError('Hessian training needs force_key: its products are derivatives of the model forces.')
    count = merged['hessian_random_probes']
    if type(count) is not int or count < 1:
        raise ValueError('hessian_random_probes must be a positive integer.')
    for key in ('hvp_mae_loss_weight', 'hvp_rmse_loss_weight'):
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be a nonnegative number.')
    compat.hessian_nodes()
    return dict(merged, form='full' if full else 'projected')


def target_keys(training):
    """The shard datasets the Hessian loss reads, for unit checks and key lists."""
    if training is None:
        return ()
    return (training['hessian_key'],) if training['form'] == 'full' else (training['hvp_key'], training['hvp_probe_key'])


def stored_probe_count(files, dataset):
    """k, the probes per frame in ``dataset`` (``[frames, atoms, k, 3]``), which must be the same everywhere."""
    import h5py

    counts = set()
    for file in files:
        with h5py.File(file, 'r') as handle:
            def visit(_, item):
                if isinstance(item, h5py.Dataset) and item.name.rsplit('/', 1)[-1] == dataset and item.ndim == 4:
                    counts.add(int(item.shape[2]))
            handle.visititems(visit)
    if len(counts) != 1:
        raise ValueError(f'The shards hold {dataset!r} with {sorted(counts) or "no"} probe counts; Hessian training '
                         'needs one.')
    return counts.pop()


def column(key, index):
    return f'{key}_{index}'


def prepare_arrays(arrays, training, count):
    """Split ``[frames, atoms, k, 3]`` products and probes into k columns of ``[frames, atoms, 3]``, or flatten a full
    Hessian to ``[frames, 3N, 3N]``, which keeps padded atoms at the end of both axes."""
    if training is None:
        return
    if training['form'] == 'full':
        key = training['hessian_key']
        hessian = arrays[key]
        arrays[key] = hessian.reshape(len(hessian), 3 * hessian.shape[1], 3 * hessian.shape[1])
        return
    for key in (training['hvp_key'], training['hvp_probe_key']):
        values = arrays.pop(key)
        if values.shape[2] != count:
            raise ValueError(f'{key!r} holds {values.shape[2]} probes per frame, not {count}.')
        for index in range(count):
            arrays[column(key, index)] = values[:, :, index, :].contiguous()


def loss_terms(force, positions, training, count):
    """The Hessian loss and its validation losses, ``(loss, {name: node})``, built on the model's force and
    positions nodes; ``count`` is the stored probes per frame (projected form)."""
    from hippynn.graphs import IdxType
    from hippynn.graphs.nodes.inputs import InputNode
    from hippynn.graphs.nodes.loss import WeightedMAELoss, WeightedMSELoss

    HVPNode, HVPVectorNode, TrueHVPNode = compat.hessian_nodes()
    pairs = []
    if training['form'] == 'full':
        hessian = InputNode('hessian_label', db_name=training['hessian_key'], index_state=IdxType.Molecules)
        for index in range(training['hessian_random_probes']):
            vector = HVPVectorNode(f'hvp_vector_{index}', (positions,), vector_type='random')
            product = HVPNode(f'node_hvp_{index}', (force, positions, vector))
            pairs.append((product, TrueHVPNode(f'true_hvp_{index}', (hessian, vector)).pred))
    else:
        for index in range(count):
            probe = InputNode(f'hvp_probe_{index}', db_name=column(training['hvp_probe_key'], index),
                              index_state=IdxType.MolAtom)
            label = InputNode(f'hvp_label_{index}', db_name=column(training['hvp_key'], index),
                              index_state=IdxType.MolAtom)
            pairs.append((HVPNode(f'node_hvp_{index}', (force, positions, probe)), label.true))
    mae = sum(WeightedMAELoss(product.hvp.pred, target, product.mask.pred) for product, target in pairs) / len(pairs)
    rmse = sum(WeightedMSELoss(product.hvp.pred, target, product.mask.pred) ** (1 / 2)
               for product, target in pairs) / len(pairs)
    loss = training['hvp_mae_loss_weight'] * mae + training['hvp_rmse_loss_weight'] * rmse
    return loss, {'HVPMAE': mae, 'HVPRMSE': rmse}


def with_hessian_losses(training_modules, training, count, force_key):
    """A checkpoint's training modules with the Hessian loss added to its own, and ``db_info``, for fine-tuning.

    The model's force output (``force_key``) and positions input carry the new terms. A checkpoint already trained
    on Hessians keeps its losses as they are.
    """
    from hippynn.experiment.assembly import assemble_for_training
    from hippynn.graphs.nodes.inputs import PositionsNode

    evaluator = training_modules.evaluator
    if 'HVPMAE' in evaluator.loss_names:
        return training_modules, evaluator.db_info
    model = training_modules.model
    forces = [node for node in model.nodes_to_compute if getattr(node, 'db_name', None) == force_key]
    positions = [node for node in model.input_nodes if isinstance(node, PositionsNode)]
    if len(forces) != 1 or len(positions) != 1:
        raise ValueError(f'Hessian fine-tuning needs the model to predict {force_key!r} from one positions input.')
    term, validation = loss_terms(forces[0], positions[0], training, count)
    [train_loss] = training_modules.loss.nodes_to_compute
    losses = dict(zip(evaluator.loss_names, _on_model(evaluator.loss.nodes_to_compute, model)))
    losses.update(validation)
    return assemble_for_training(train_loss + term, losses, plot_maker=evaluator.plot_maker)


def _on_model(validation_losses, model):
    """The validation losses, read from ``model``'s own nodes.

    HIPPYNN assembles validation losses on a deep copy of the graph, so a checkpoint's validation losses read
    copies of its model nodes. Each copied prediction or target input is replaced by the model node's own, found by
    name, so that assembling again gives one model.
    """
    from hippynn.graphs import get_subgraph
    from hippynn.graphs.gops import replace_node
    from hippynn.graphs.nodes.base.base import LossPredNode, LossTrueNode

    nodes = {}
    for node in get_subgraph(model.nodes_to_compute):
        nodes.setdefault(node.name, []).append(node)
    for node in get_subgraph(validation_losses):
        if isinstance(node, (LossPredNode, LossTrueNode)):
            matches = nodes.get(node.origin_node.name, [])
            if len(matches) != 1:
                raise ValueError(f'Cannot find the model node {node.origin_node.name!r} that a validation loss reads.')
            replace_node(node, matches[0].pred if isinstance(node, LossPredNode) else matches[0].true)
    return validation_losses
