"""Chemical symbols, atomic numbers and van der Waals radii, looked up for whole arrays at once."""

import numpy as np
from ase.data import chemical_symbols
from ase.data.vdw_alvarez import vdw_radii as _ALVAREZ_RADII

#: The largest tabulated van der Waals radius, in Å: how far a ``vdw_clearance`` check can reach.
MAX_VDW_RADIUS = float(np.nanmax(_ALVAREZ_RADII))


def symbol_text(value):
    """A stored symbol as text: HDF5 gives bytes, ASE and NumPy give str."""
    return value.decode('utf-8') if isinstance(value, (bytes, np.bytes_)) else str(value)


def atomic_numbers_of(values):
    """Atomic numbers, as int64, for an array of symbols (bytes or text, any shape); atomic numbers pass through.

    Symbols stored as bytes of up to two characters are looked up through a table indexed by their bytes, so a
    million frames of species convert at array speed; other symbols convert once per distinct symbol. An unknown
    symbol raises ``KeyError``.
    """
    from ase.data import atomic_numbers
    array = np.asarray(values)
    if array.dtype.kind in 'iu':
        return array
    if array.dtype.kind == 'S' and array.dtype.itemsize <= 2:
        pairs = array.astype('S2').view(np.uint8).reshape(*array.shape, 2)
        codes = pairs[..., 0].astype(np.int32) << 8 | pairs[..., 1]
        table = np.zeros(1 << 16, dtype=np.int64)
        for code in np.flatnonzero(np.bincount(codes.ravel(), minlength=1 << 16)):
            table[code] = atomic_numbers[bytes([code >> 8, code & 255]).rstrip(b'\0').decode('utf-8')]
        return table[codes]
    if array.dtype.kind not in 'SUO':
        raise ValueError(f'Species must be chemical symbols or atomic numbers, not {array.dtype}.')
    distinct, inverse = np.unique(array.ravel(), return_inverse=True)
    numbers = np.array([atomic_numbers[symbol_text(symbol)] for symbol in distinct], dtype=np.int64)
    return numbers[inverse].reshape(array.shape)


def vdw_radii(numbers):
    """Alvarez's van der Waals radii (Dalton Trans. 2013, as ASE tabulates them) of ``numbers``, in Å."""
    numbers = np.asarray(numbers)
    # ASE's table ends before the last known element. Index 0 is the missing-radius entry.
    in_table = (numbers > 0) & (numbers < len(_ALVAREZ_RADII))
    radii = _ALVAREZ_RADII[np.where(in_table, numbers, 0)]
    if not np.isfinite(radii).all():
        missing = sorted({chemical_symbols[z] if 0 < z < len(chemical_symbols) else str(z)
                          for z in numbers[~np.isfinite(radii)]})
        raise ValueError(f'vdw_clearance needs van der Waals radii, which ASE does not tabulate for {missing}. '
                         'For structures with these elements, set vdw_clearance to 0.')
    return radii


def vdw_clearance(value, name='vdw_clearance'):
    """The validated fraction of summed van der Waals radii, or None for zero or an omitted setting."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a number from 0 to 1, where 0 keeps only the covalent clearances, '
                         f'not {value!r}.')
    return float(value) or None
