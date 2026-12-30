"""Sketched tangent rows of energy functionals, by forward mode or batched reverse mode.

Forward mode pushes each sketch direction through the model with ``torch.func.jvp``, batched over a chunk
of directions with ``vmap``. It costs about p evaluations and gives rows for every output at once. Batched
reverse mode backpropagates each output with ``is_grads_batched`` and projects the parameter gradients onto
the sketch. It costs about one backward pass per output, and works for any model that supports autograd to
third order. The default chooses forward mode when the adapter supports it and the outputs outnumber
half the sketch width. In forward mode, ``direction_batch`` pushes at most that many directions through the
model at once. Peak memory scales with it, and the rows don't depend on it.
"""

from dataclasses import dataclass

import torch
from torch.func import grad, jacrev, jvp, vjp, vmap

from alframework.ml_interfaces.ntk.adapter import check_finite

ENGINES = ("auto", "forward", "reverse")
#: Maximum number of outputs differentiated together in one reverse-mode pass.
_OUTPUT_CHUNK = 256


@dataclass(frozen=True)
class RowRequest:
    """Which functionals to evaluate, and which of them need sketched rows.

    ``energy`` and ``forces`` request rows for every state's energy and for every force component.
    With ``force_atom_indices``, the force values and rows follow that selection's order.
    ``force_probes`` ``[k, N, 3]`` request rows for the projections wᵀF. ``hvp_probes`` ``[k, N, 3]``
    request rows for every component of H v. ``bilinear_probes`` ``(u, v)``, each ``[k, N, 3]``, request
    rows for u_kᵀ H v_k. Force values are returned whenever any derivative is needed, or when
    ``force_values`` is set.
    """

    energy: bool = True
    forces: bool = False
    force_probes: torch.Tensor = None
    hvp_probes: torch.Tensor = None
    bilinear_probes: tuple = None
    force_values: bool = False
    force_atom_indices: tuple = None

    @property
    def row_keys(self):
        keys = []
        if self.energy:
            keys.append("energy")
        if self.forces:
            keys.append("forces")
        if self.force_probes is not None:
            keys.append("force_projection")
        if self.hvp_probes is not None:
            keys.append("hvp")
        if self.bilinear_probes is not None:
            keys.append("bilinear")
        return tuple(keys)

    @property
    def needs_derivatives(self):
        return (self.forces or self.force_values or self.force_probes is not None
                or self.hvp_probes is not None or self.bilinear_probes is not None)

    def output_count(self, n_states, n_atoms):
        count = 0
        if self.energy:
            count += 1
        if self.forces:
            count += 3 * (n_atoms if self.force_atom_indices is None else len(self.force_atom_indices))
        if self.force_probes is not None:
            count += len(self.force_probes)
        if self.hvp_probes is not None:
            count += 3 * n_atoms * len(self.hvp_probes)
        if self.bilinear_probes is not None:
            count += len(self.bilinear_probes[0])
        return n_states * count


def _assemble(energy, gradient, hvp_of, request):
    """Build the requested values from the energy ``[S]``, its gradient ``[S, N, 3]``, and an HVP function."""
    values = {"energy": energy}
    if gradient is None:
        return values
    forces = -gradient
    values["forces"] = forces if request.force_atom_indices is None else forces[:, request.force_atom_indices, :]
    if request.force_probes is not None:
        values["force_projection"] = torch.einsum("snc,knc->sk", forces, request.force_probes)
    if request.hvp_probes is not None:
        values["hvp"] = torch.stack([hvp_of(v) for v in request.hvp_probes], dim=1)  # [S, k, N, 3]
    if request.bilinear_probes is not None:
        u, v = request.bilinear_probes
        values["bilinear"] = torch.stack([(hvp_of(vk) * uk).sum((-1, -2)) for uk, vk in zip(u, v)], dim=1)
    return values


def _functional_values(adapter, structure, request, params):
    """Values as pure functions of ``params``, for use inside ``torch.func`` transforms."""
    x0 = structure.positions

    def energy(x):
        return adapter.energies(structure, x, params)

    if not request.needs_derivatives:
        return _assemble(energy(x0), None, None, request)
    gradient_of = jacrev(energy)

    def hvp_of(v):
        return jacrev(lambda x: (gradient_of(x) * v).sum((-1, -2)))(x0)

    return _assemble(energy(x0), gradient_of(x0), hvp_of, request)


def _autograd_values(adapter, structure, request):
    """Values with autograd graphs to the live parameters, kept for differentiation."""
    x = structure.positions.detach().clone().requires_grad_(request.needs_derivatives)
    energy = adapter.energies(structure, x)
    if not request.needs_derivatives:
        return _assemble(energy, None, None, request)

    def gradient(outputs):
        rows = []
        for value in outputs:
            g = torch.autograd.grad(value, x, create_graph=True, allow_unused=True)[0] if value.requires_grad else None
            rows.append(torch.zeros_like(x) if g is None else g)
        return torch.stack(rows)

    g = gradient(energy)
    return _assemble(energy, g, lambda v: gradient((g * v).sum((-1, -2))), request)


def _batched_directions(directions, size):
    """Split a ``{name: [count, ...]}`` chunk of sketch directions into pieces of at most ``size``."""
    count = len(next(iter(directions.values())))
    if size is None or size >= count:
        return [directions]
    return [{name: block[start:start + size] for name, block in directions.items()} for start in range(0, count, size)]


def _forward_rows(adapter, values, sketch, keys, direction_batch):
    params = adapter.parameter_values()
    if tuple(params) != sketch.names:
        raise ValueError("The sketch does not match the adapter's trainable parameters.")

    def tangent(directions):
        return {key: value for key, value in jvp(values, (params,), (directions,))[1].items() if key in keys}

    with adapter.forward_context():
        primal = {key: value.detach() for key, value in values(params).items()}
        chunks = [vmap(tangent)(piece) for c in range(sketch.n_chunks)
                  for piece in _batched_directions(sketch.tangents(c), direction_batch)] if keys else []
    rows = {key: torch.cat([chunk[key] for chunk in chunks]).movedim(0, -1).detach() for key in keys}
    return primal, rows


def _flat_gradients(part, parameters, adapter, *, create_graph=False):
    """Parameter gradients ``[len(part), P]`` of each output, batched when the model's backward allows it.

    With ``create_graph``, they can be differentiated again. One output then takes a plain backward pass, which more
    models support than a batched one.
    """
    def flatten(grads, count):
        return torch.cat([(g if g is not None else torch.zeros(count, *p.shape, dtype=p.dtype, device=p.device))
                          .reshape(count, -1) for g, p in zip(grads, parameters)], dim=1)

    if not part.requires_grad:
        return flatten([None] * len(parameters), len(part))
    if getattr(adapter, "_ntk_batched_reverse", True) and not (create_graph and len(part) == 1):
        eye = torch.eye(len(part), dtype=part.dtype, device=part.device)
        try:
            grads = torch.autograd.grad(part, parameters, grad_outputs=eye, retain_graph=True,
                                        create_graph=create_graph, allow_unused=True, is_grads_batched=True)
            return flatten(grads, len(part))
        except RuntimeError:
            # Some backward formulas can't be batched. Remember that for this adapter and loop instead.
            adapter._ntk_batched_reverse = False
    rows = []
    for value in part:
        grads = torch.autograd.grad(value, parameters, retain_graph=True, create_graph=create_graph,
                                    allow_unused=True)
        rows.append(flatten([None if g is None else g[None] for g in grads], 1))
    return torch.cat(rows)


def _live_parameters(adapter, sketch):
    live = adapter.live_parameters()
    if tuple(live) != sketch.names:
        raise ValueError("The sketch does not match the adapter's trainable parameters.")
    return list(live.values())


def _reverse_rows(adapter, evaluate, sketch, keys, output_chunk):
    parameters = _live_parameters(adapter, sketch)
    with adapter.reverse_context():
        values = evaluate()
        rows = {}
        for key in keys:
            flat = values[key].reshape(-1)
            blocks = []
            for start in range(0, len(flat), output_chunk):
                gradient = _flat_gradients(flat[start:start + output_chunk], parameters, adapter)
                blocks.append(sketch.project(gradient.to(sketch.dtype)))
            rows[key] = torch.cat(blocks).reshape(*values[key].shape, sketch.width).detach()
    return {key: value.detach() for key, value in values.items()}, rows


def compute_rows(adapter, structure, request, sketch, *, engine="auto", output_chunk=_OUTPUT_CHUNK,
                 direction_batch=None):
    """Return ``(values, rows)`` for one structure.

    ``values[key]`` holds the predictions (energies ``[S]``, forces ``[S, N, 3]`` or ``[S, M, 3]`` for a
    selection of ``M`` atoms, projections ``[S, k]``,
    HVPs ``[S, k, N, 3]``). ``rows[key]`` holds the sketched rows, with an extra trailing ``[p]`` axis, for
    the keys in ``request.row_keys``. ``direction_batch`` bounds the directions per forward-mode pass, and
    ``output_chunk`` the outputs per reverse-mode pass; both trade speed for peak memory without changing rows.
    """
    def functional(params):
        return _functional_values(adapter, structure, request, params)

    def reverse():
        return _autograd_values(adapter, structure, request)

    n_outputs = request.output_count(len(adapter.state_names), structure.n_atoms)
    return _differentiate(adapter, sketch, request.row_keys, n_outputs, functional, reverse,
                          engine, output_chunk, direction_batch)


def _differentiate(adapter, sketch, keys, n_outputs, functional, reverse, engine, output_chunk, direction_batch):
    """Choose the derivative engine and check predictions and rows for either one structure or a group."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}.")
    if direction_batch is not None and (type(direction_batch) is not int or direction_batch < 1):
        raise ValueError("direction_batch must be a positive integer or None.")
    if engine == "auto":
        many = n_outputs > sketch.width // 2
        engine = "forward" if adapter.supports_forward and many else "reverse"
    if engine == "forward" and not adapter.supports_forward:
        raise ValueError(f"{type(adapter).__name__} does not support forward-mode rows.")
    with torch.inference_mode(False), torch.enable_grad():
        if engine == "forward":
            values, rows = _forward_rows(adapter, functional, sketch, keys, direction_batch)
        else:
            values, rows = _reverse_rows(adapter, reverse, sketch, keys, output_chunk)
    check_finite("predictions or NTK rows", *values.values(), *rows.values())
    return values, rows


def signal_outputs(evaluate, x, system_idx, n_systems, *, forces=None, bilinear=None):
    """Yield the outputs a signal averages, each with one value ``[n_systems]`` per system and a graph to ``x``.

    ``evaluate(x)`` gives each system's energy, or a combination of its states'. By default that is the only output.
    ``forces`` ``[k, N, 3]`` holds one direction w per output for the projections wᵀF, and ``bilinear`` a pair
    ``(u, v)`` of these for uᵀHv.
    """
    def derivative(value, direction=None):
        if value.requires_grad:
            result, = torch.autograd.grad(value, x, grad_outputs=direction, allow_unused=True, create_graph=True)
            if result is not None:
                return result
        return torch.zeros_like(x)

    def by_system(products):
        return products.new_zeros(n_systems).index_add(0, system_idx, products.sum(-1))

    energies = evaluate(x)
    if forces is None and bilinear is None:
        yield energies
        return
    gradient = derivative(energies.sum())  # Systems do not interact, so this holds each one's own.
    if forces is not None:
        for w in forces:
            yield by_system(-gradient * w)
    else:
        for u, v in zip(*bilinear):
            yield by_system(derivative(gradient, v) * u)


def deviation_gradient(adapter, x, outputs, divisor, system_idx, sketch, posterior):
    """σ = sqrt(Σ_j var(q_j) / divisor) over each system's outputs q_j, and its gradient ``[N, 3]`` in ``x``.

    ``outputs(x)`` yields the outputs as :func:`signal_outputs` does. The sketched row of one is r = S ∂q/∂θ, and its
    posterior variance has the slope ∂var/∂r. So ∂var/∂x = ∂/∂x ⟨∂q/∂θ, Sᵀ ∂var/∂r⟩ with the second factor held fixed.
    That is one more backward pass per output for all the systems together, however many coordinates there are.
    """
    parameters = _live_parameters(adapter, sketch)
    with torch.inference_mode(False), torch.enable_grad(), adapter.reverse_context():
        x = x.detach().clone().requires_grad_(True)
        variance, gradient = 0, torch.zeros_like(x)
        for values in outputs(x):
            tangents = _flat_gradients(values, parameters, adapter, create_graph=True).to(sketch.dtype)
            contribution, slopes = posterior.variance_slope(sketch.project(tangents.detach()))
            variance = variance + contribution
            if tangents.requires_grad:
                # The outputs share a graph, which is freed with the generator after the last one.
                part, = torch.autograd.grad((tangents * sketch.lift(slopes)).sum(), x, retain_graph=True,
                                            allow_unused=True)
                gradient += 0 if part is None else part
    deviation = (variance / divisor).sqrt()
    # The gradient is zero where σ is zero, which has no defined slope.
    scale = torch.where(deviation > 0, 1 / (2 * divisor * deviation), 0)
    return deviation, gradient * scale[system_idx, None]


def packed_force_rows(adapter, x, evaluate, counts, requests, sketch, *, engine, direction_batch=None):
    """Differentiate one packed ground-state graph and split its rows in the original atom order.

    Each frame gets its usual probes and atom indices. Forward mode shares each sketch direction across the
    systems. Reverse mode differentiates the distinct outputs in bounded blocks to limit intermediate storage.
    """
    keys = requests[0].row_keys
    sizes = [n if r.force_atom_indices is None else len(r.force_atom_indices) for r, n in zip(requests, counts)]
    if "bilinear" in keys:
        # The Hessian is block diagonal. Apply one direction per frame together, then take the
        # inner product within each frame so no trajectory contributes to another's score.
        u, v = (torch.cat([r.bilinear_probes[i] for r in requests], dim=1) for i in (0, 1))

    def ground_state(energies):
        if energies.shape != (1, len(counts)):
            raise ValueError(f"{type(adapter).__name__}.packed_energies must supply energies of shape "
                             f"(1, {len(counts)}). Received {tuple(energies.shape)}.")
        return energies[0]

    def outputs(energies, forces, hvp_of=None):
        result = {"energy": energies, "forces": forces}
        parts = forces.split(counts)
        if "bilinear" in keys:
            products = torch.stack([hvp_of(direction) for direction in v]) * u
            result["bilinear"] = torch.stack([part.sum((-1, -2)) for part in products.split(counts, dim=1)])
        if "force_projection" in keys:
            result["force_projection"] = torch.stack([
                torch.einsum("nc,knc->k", f, r.force_probes) for f, r in zip(parts, requests)])
        if "forces" in keys and any(r.force_atom_indices is not None for r in requests):
            result["forces"] = torch.cat([f if r.force_atom_indices is None else f[r.force_atom_indices, :]
                                           for f, r in zip(parts, requests)])
        return result

    def functional(params):
        def total(positions):
            energies = ground_state(evaluate(positions, params))
            return energies.sum(), energies

        # Systems do not interact, so the derivative of the sum gives each system's own forces.
        gradient = grad(total, has_aux=True)
        if "bilinear" in keys:
            derivative, pullback, energies = vjp(gradient, x, has_aux=True)
            return outputs(energies, -derivative, lambda direction: pullback(direction)[0])
        derivative, energies = gradient(x)
        return outputs(energies, -derivative)

    def reverse():
        energies = ground_state(evaluate(x.requires_grad_(True)))

        def gradient(value, direction=None):
            if value.requires_grad:
                result, = torch.autograd.grad(value, x, grad_outputs=direction, allow_unused=True, create_graph=True)
                if result is not None:
                    return result
            return torch.zeros_like(x)

        derivative = gradient(energies.sum())
        return outputs(energies, -derivative, lambda direction: gradient(derivative, direction))

    n_outputs = sum(r.output_count(1, n) for r, n in zip(requests, counts))
    # Use the same derivative block sizes as single-structure scoring.
    _, rows = _differentiate(adapter, sketch, keys, n_outputs, functional, reverse, engine,
                             output_chunk=_OUTPUT_CHUNK, direction_batch=direction_batch)
    split = {key: (v.split(sizes) if key == "forces" else v.unbind()) for key, v in rows.items()}
    return [{key: blocks[i][None] for key, blocks in split.items()} for i in range(len(counts))]
