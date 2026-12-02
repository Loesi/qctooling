import pathlib, io
from functools import wraps, partial
import numpy as np
import numpy.typing as npt
from datetime import datetime
from typing import Callable, TypeVar, Union, ParamSpec, List
from .writerBase import WriterBase
from ..classes import Wfn, l2orb, Basis_grp, Xyz, elements
from ..util import catch_errors



class XYZWriter(WriterBase):
    xyz: Xyz

    def write(self) -> bool:
        lines = []
        n_atoms = len(self.xyz.elements)
        lines.append(str(n_atoms) + "\n")
        lines.append("Exported by qctooling" + "\n")
        e = self.xyz.elements
        c = self.xyz.coordinates
        for i in range(n_atoms):
            lines.append(f"{e[i]:<3}{c[i,0]:>16.10f}{c[i,1]:>16.10f}{c[i,2]:>16.10f}" + "\n")

        path = self.path / (self.baseName + ".xyz")
        with path.open("w") as f:
            self.logger.debug(f"Opened {path}")
            try:
                f.writelines(lines)
            except Exception as err:
                self.logger.error(f"Error while writing to {path}: {err}")
                return False

            self.logger.info(f"Successfully writen {n_atoms} to {path}.")
            return True
