import warnings
import numpy as np
import numpy.typing as npt
from typing import Tuple, Literal
from ..classes import Wfn, Excited_State, elements

def lowdin_mo_weights(wfn: Wfn) -> npt.NDArray:
    """Generates the contribution of each AO to each MO.
    Similar to ORCAs Reduced Orbital Population per MO"""
    return np.abs(wfn.c @ wfn.sqrtS) ** 2

def _resolve_ao_density(
    wfn: Wfn,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    if excitation is not None and density is not None:
        raise ValueError("Provide either 'excitation' or 'density', not both.")

    if density is not None:
        d = np.asarray(density, dtype=np.float64)
    elif excitation is not None:
        d = wfn.ao_density + excitation.ao_difference_density(wfn)
    else:
        d = wfn.ao_density

    expected = wfn.ao_density.shape
    if d.ndim == 2 and expected[0] == 1:
        d = d[None, ...]
    if d.shape != expected:
        raise ValueError(
            f"Expected AO density with shape {expected}, got {d.shape}."
        )
    return d

def lowdin_density_matrix(
    wfn: Wfn,
    *,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Generate the Löwdin-transformed density matrix S^(1/2) D S^(1/2)."""
    d = _resolve_ao_density(wfn, excitation, density)
    return wfn.sqrtS @ d @ wfn.sqrtS

def lowdin_ao_populations(
    wfn: Wfn,
    *,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
    by_spin: bool = False,
) -> npt.NDArray:
    """Generate diagonal elements of lowdin_density_matrix."""
    lmat = lowdin_density_matrix(wfn, excitation=excitation, density=density)
    pop = np.diagonal(lmat, axis1=-2, axis2=-1)
    return pop if by_spin else pop.sum(axis=0)

def _sum_by_ao_group(values, ao_to_group, n_groups):
    """Sum the last (AO) axis into groups; preserve all leading axes."""
    out = np.zeros((*values.shape[:-1], n_groups), dtype=values.dtype)
    np.add.at(
        np.moveaxis(out, -1, 0),
        ao_to_group,
        np.moveaxis(values, -1, 0),
    )
    return out

def lowdin_reduced_mo_weights(wfn, ao_to_group, n_groups):
    return _sum_by_ao_group(
        lowdin_mo_weights(wfn), ao_to_group, n_groups
    )

def lowdin_atomic_populations(
    wfn,
    *,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
    by_spin=False,
):
    ao_to_atom = np.repeat(
        [b.atom_idx for b in wfn.basis],
        [b.n_orb for b in wfn.basis],
    )
    return _sum_by_ao_group(
        lowdin_ao_populations(
            wfn,
            excitation=excitation,
            density=density,
            by_spin=by_spin,
        ),
        ao_to_atom,
        len(wfn.xyz.elements),
    )

def lowdin_atomic_charges(
    wfn: Wfn,
    *,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray:
    z_ref = np.array([elements.index(e) for e in wfn.xyz.elements])
    return z_ref - lowdin_atomic_populations(wfn, excitation=excitation, density=density)

def lowdin_atomic_spin_populations(
    wfn: Wfn,
    *,
    excitation: Excited_State | None = None,
    density: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray:
    pop = lowdin_atomic_populations(wfn, excitation=excitation, density=density, by_spin=True)
    if pop.shape[0] == 1:
        return np.zeros_like(pop[0])
    alpha, beta = pop
    return alpha - beta




def loewDensity(wfn: Wfn) -> npt.NDArray:
    raise DeprecationWarning("Use lowdin_mo_weights(wfn) instead")

def loewAO_Occ_by_spin(wfn: Wfn) -> np.ndarray[Tuple[Literal[2],int]]:
    raise DeprecationWarning("Use lowdin_ao_populations(wfn, by_spin=True) instead")

def loewAO_Occ(wfn: Wfn) -> npt.NDArray[np.float64]:
    raise DeprecationWarning("Use lowdin_ao_populations(wfn, by_spin=False) instead")

def loewCharges(wfn:Wfn) -> npt.NDArray:
    raise DeprecationWarning("Use lowdin_atomic_charges(wfn) instead")

def loewSpinPop(wfn:Wfn) -> npt.NDArray:
    raise DeprecationWarning("Use lowdin_atomic_spin_populations(wfn) instead")

    
    