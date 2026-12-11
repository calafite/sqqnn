# author: Walter Linhares
# created: 2026-12-11
# modified: 2026-12-11
"""random number helper shared by every estimator.

the package keeps no global random state. an estimator that needs randomness
takes a random_state parameter and turns it into a generator with this module.
"""

import numpy as np

__all__ = ["RandomState", "make_rng"]

RandomState = int | np.integer | np.random.Generator | np.random.RandomState | None

SEED_LIMIT = 2**31 - 1


def make_rng(random_state: RandomState) -> np.random.Generator:
    """turn a random_state parameter into a numpy generator.

    an integer seeds a fresh generator, so equal seeds give equal streams. a
    generator is returned as it is, so callers share its stream on purpose. a
    legacy random state object is used once to draw a seed, which keeps the
    result reproducible but not identical to the legacy stream. none gives an
    unseeded generator.

    params: seed, generator, legacy random state or none.
    returns: a numpy generator.
    raises: TypeError when the value has another type, ValueError on a
    negative seed.
    """
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, np.random.RandomState):
        return np.random.default_rng(random_state.randint(SEED_LIMIT))
    if random_state is None:
        return np.random.default_rng()
    if isinstance(random_state, int | np.integer) and not isinstance(
        random_state, bool
    ):
        if random_state < 0:
            raise ValueError(f"random_state must not be negative, got {random_state}")
        return np.random.default_rng(int(random_state))
    raise TypeError(
        "random_state must be an int, a numpy generator, a numpy random state or "
        f"None, got {type(random_state).__name__}"
    )
