"""Fit native CPA to M04 fluorescence populations at the measured well times."""

import hashlib

import numpy as np

from .m04_benchmark import FEATURES
from .m04_population import main
from .population_cpa import METHOD, fit_snapshots, parameters, predict, runtime


def fit(train, device, seed):
    origins = {}
    cases = []
    for initial, target, hours in train:
        identity = hashlib.sha256(initial.tobytes()).digest()
        origins.setdefault(identity, initial)
        cases.append((target, hours, identity))
    validation = set(sorted(origins)[::5])
    snapshots = [(initial, 0.0, np.full(len(initial), identity in validation, dtype=bool))
                 for identity, initial in origins.items()]
    snapshots.extend((target, hours, np.full(len(target), identity in validation, dtype=bool))
                     for target, hours, identity in cases)
    return fit_snapshots(snapshots, FEATURES, device, seed)


if __name__ == "__main__":
    main(method=METHOD, method_file=__file__, runtime=runtime, fit=fit, predict=predict,
         parameters={**parameters(), "description": __doc__,
                     "inner_validation": "every fifth distinct initial population ordered by digest, with its targets"})
