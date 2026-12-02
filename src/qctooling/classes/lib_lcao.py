from dataclasses import dataclass
from functools import cached_property
import numpy as np
import numpy.typing as npt
from scipy.linalg import sqrtm
from typing import Literal, List, Union, Tuple, Protocol

from .lib_xyz import Xyz, elements
from ..intor import overlap, kinetic, nuclear, position

l2orb = ["s", "p", "d", "f", "g"]
cs = {
    "p": ["y", "z", "x"],
    "d": ["xy", "yz", "z2", "xz", "x2-y2"],
    "f": ["y(3x2-y2)", "xyz", "yz2", "z3", "xz2", "z(x2-y2)", "x(x2-3y2)"]
}

@dataclass(frozen=True)
class Basis_grp:
    """
    Stores a basis function, m is used as Azimuthal Order (along Condon-Shortly) and not as magnetic qn
    """
    atom_idx: int
    n: int
    l: int
    alpha: npt.NDArray[np.float64]
    coeff: npt.NDArray[np.float64]
    otype: Literal['Spherical', 'Carthesian'] = 'Spherical'

    def __post_init__(self) -> None:
        assert self.l < self.n, f"Azimuthal quantum number has to be lower than principal quantum number, got {self.l}, {self.n}"
        assert abs(self.l) <= self.n, f"Absolute of magnetic order number has to be lower or equal to the azimuthal quantum number"

    def __str__(self) -> str:
        shell = l2orb[self.l]
        return f"{self.n}{shell}"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Basis_grp):
            raise ValueError()
        return all([
            self.atom_idx == other.atom_idx,
            self.n == other.n,
            self.l == other.l,
            bool(np.all(np.isclose(self.alpha, other.alpha))),
            bool(np.all(np.isclose(self.coeff, other.coeff))),
            self.otype == other.otype,
        ])

    def asCat(self):
        return Basis_grp(self.atom_idx, self.n, self.l, self.alpha, self.coeff, 'Carthesian')

    @property
    def n_orb(self) -> int:
        if self.otype == 'Spherical':
            return 2 * self.l + 1
        elif self.otype == 'Carthesian':
            return int((self.l + 1) * (self.l + 2) / 2)
        else:
            raise ValueError(f"Only 'Spherical' and 'Carthesian' are valid otypes not: {self.otype}")

    @property
    def asTuple(self) -> Tuple[int,int,npt.ArrayLike,npt.ArrayLike]:
        return (self.atom_idx, self.l, self.alpha, self.coeff[:,None])

@dataclass(frozen=True)
class Wfn:
    basis: List[Basis_grp] # as unnormalized coeffs (N_cont * d_k)
    xyz: Xyz
    c: npt.NDArray[np.float64]
    o: npt.NDArray[np.float64]
    e: npt.NDArray[np.float64]
    s: npt.NDArray[np.bool]
    i: npt.NDArray[np.str_]
    name: str = ""

    @cached_property
    def _basis_str(self) -> List[Tuple[str, str, int, str, str]]:
        vals = []
        for b in self.basis:
            match b.l:
                case 0:
                    vals += [
                        (b.atom_idx, self.xyz.elements[b.atom_idx], b.n, "s", "")
                        ]
                case 1:
                    vals += [
                        (b.atom_idx, self.xyz.elements[b.atom_idx], b.n, "p", m)
                        for m in ["x", "y", "z"]
                        ]
                case 2:
                    vals += [
                        (b.atom_idx, self.xyz.elements[b.atom_idx], b.n, "d", m)
                        for m in ["z2", "xz", "yz", "x2y2", "xy"]
                        ]
                case 3:
                    vals += [
                        (b.atom_idx, self.xyz.elements[b.atom_idx], b.n, "f", m)
                        for m in ["z3", "xz2", "yz2", "z(x2-y2)", "xyz", "x(x2-3y2)", "y(3x2-y2)"]
                        ]
                case 4:
                    vals += [
                        (b.atom_idx, self.xyz.elements[b.atom_idx], b.n, "f", m)
                        for m in ["+0", "+1", "-1", "+2", "-2", "+3", "-3", "+4", "-4"]
                        ]
                case _:
                    raise NotImplementedError("Not yet added order for l = {b.l} orbitals")
        return vals

    def basis_str(self, fmt: str = "{i:03d}{e}-{n}{l}{m}") -> npt.NDArray[np.str_]:
        """
        Returns a string for each AO in the Basis. Custom formaters can use 'i' for the AtomIDX, 'e' for the element,
        and 'n', 'l' and 'm' for the quantum numbers. Default formatting is '{i:03d}{e}-{n}{l}{m}'
        """
        vals = self._basis_str
        try:
            strs = [
                fmt.format(i=idx, e=element, n=n, l=l, m=m)
                for idx, element, n, l, m in vals
            ]
        except (KeyError, IndexError) as e:
            raise ValueError(
                f"Invalid format string {format!r}: unknown field {e}. "
                f"Valid fields: idx, element, l, m"
            ) from e
        return np.array(strs, dtype=np.str_)

    @cached_property
    def n_orb(self) -> int:
        return sum(b.n_orb for b in self.basis)

    def S_cross(self, other: "Wfn") -> npt.NDArray[np.float64]:
        n_atom1, n_atom2 = len(self.xyz.elements), len(other.xyz.elements)
        n_ao1, n_ao2 = self.n_orb, other.n_orb

        large_ovlp_mat = overlap(
            np.concat([self.xyz.coordinates, other.xyz.coordinates], axis=0),
            [b.asTuple for b in self.basis] + [(b.asTuple[0]+n_atom1, *b.asTuple[1:]) for b in other.basis]
            )

        return large_ovlp_mat[:n_ao1, n_ao1:]

    @cached_property
    def S(self) -> npt.NDArray[np.float64]:
        return overlap(self.xyz.coordinates, [b.asTuple for b in self.basis])

    @cached_property
    def sqrtS(self) -> npt.NDArray[np.float64]:
        return sqrtm(self.S)

    @cached_property
    def sqrtS_inv(self) -> npt.NDArray[np.float64]:
        return np.linalg.inv(self.sqrtS)

    @cached_property
    def position(self) -> npt.NDArray[np.float64]:
        return position(self.xyz.coordinates, [b.asTuple for b in self.basis])

    @cached_property
    def density(self) -> Union[npt.NDArray[np.float64], Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        C_occ = self.o[:,:,None] * self.c
        if self.c.shape[0] != 1:
            return (C_occ[0].T @ C_occ[0], C_occ[1].T @ C_occ[1])
        else:
            return (C_occ[0]/2).T @ (C_occ[0]/2)
        
    @cached_property
    def charge(self) -> int:
        n_e = int(np.sum(self.o))
        n_p = sum(elements.index(e) for e in self.xyz.elements)
        return n_e - n_p

    @cached_property
    def spin(self) -> int:
        if self.o.shape[0] == 1:
            return 0
        return int(np.abs(np.sum(self.o[0]) - np.sum(self.o[1])))


def _get_tdens(X: npt.NDArray, C: npt.NDArray, offset: int):
    return C.T[:, offset:offset + X.shape[0]] @ X @ C[offset + X.shape[0]: offset + X.shape[0] + X.shape[1]]

@dataclass(frozen=True)
class CIstate:
    multiplicity: int
    iroot: int
    energy: float
    X: Tuple[npt.NDArray, ...]
    offset: Tuple[int, ...]

    def get_AO_Tdens(self, wfn: Wfn) -> Tuple[npt.NDArray[np.float64], ...]:
        return tuple(_get_tdens(
                x,
                wfn.c[i if wfn.c.shape[0]>= i else 0],
                self.offset[i],
            ) for i, x in enumerate(self.X))

    def get_MO_Tdens(self, wfn: Wfn) -> Tuple[npt.NDArray[np.float64], ...]:
        return tuple(np.concat([np.zeros((o,x.shape[1])), x], axis=0) for o, x in zip(self.offset, self.X))

    def n_spin_states(self) -> int:
        return len(self.X)


class Excited_State(Protocol):
    def get_MO_Tdens(self, wfn: Wfn) -> Tuple[npt.NDArray[np.float64], ...]:
        ...

    def get_AO_Tdens(self, wfn: Wfn) -> Tuple[npt.NDArray[np.float64], ...]:
        ...

    def n_spin_states(self) -> int:
        ...