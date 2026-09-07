import numpy as np
from ribs._utils import check_batch_shape
from ribs.emitters._emitter_base import EmitterBase


class UniformEmitter(EmitterBase):
    def __init__(self,
                 archive,
                 bounds,
                 *,
                 x0=None,
                 initial_solutions=None,
                 batch_size=64,
                 seed=None):
        self._batch_size = batch_size
        self._initial_solutions = None

        if initial_solutions is not None:
            self._initial_solutions = np.asarray(initial_solutions,
                                                 dtype=archive.dtype)
            check_batch_shape(self._initial_solutions, "initial_solutions",
                              archive.solution_dim, "archive.solution_dim")

        EmitterBase.__init__(
            self,
            archive,
            solution_dim=archive.solution_dim,
            bounds=bounds,
        )
        self._rng = np.random.default_rng(seed)

    @property
    def initial_solutions(self):
        """numpy.ndarray: The initial solutions which are returned when the
        archive is empty (if x0 is not set)."""
        return self._initial_solutions

    @property
    def batch_size(self):
        """int: Number of solutions to return in :meth:`ask`."""
        return self._batch_size

    def ask(self):
        if self._initial_solutions is not None:
            return np.clip(self._initial_solutions, self.lower_bounds,
                            self.upper_bounds)

        return self._rng.uniform(
            low=self.lower_bounds,
            high=self.upper_bounds,
            size=(self._batch_size, self.solution_dim)
        )
