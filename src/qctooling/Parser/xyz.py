import numpy as np

from ..classes import Xyz
from .parserBase import ParserBase

class XYZParser(ParserBase):

    def parse(self):
        path = self.path / (self.baseName + ".xyz")
        with path.open("r") as f:
            self.logger.debug(f"Opened {path}")

            n_atoms = int(f.readline().strip())
            comment = f.readline().strip()
            elements = np.zeros(n_atoms, dtype=np.str_)
            coordinates = np.zeros((n_atoms, 3))
            for i in range(n_atoms):
                words = f.readline().split()
                elements[i] = words[0]
                coordinates[i] = np.array(words[1:], dtype=np.float64)
            self.logger.info(f"Read all {n_atoms} from file.")

            tmp = f.readline()
            if not (tmp == "\n" or tmp == ""):
                self.logger.error(f"Expected EOF but got {tmp} in {path}")
                return None
        return Xyz(elements, coordinates)
