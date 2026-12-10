"""Sensor coordinates shared by signal subspace matching and its derivatives."""

import numpy as np


def ssm_coordinates(data, leadfields, channel_types, *, whitened):
    """Use one metric for both measurements and candidate dictionaries.

    PCA whitening mixes physical channels even at full rank. Only balance
    physical sensor types when no noise whitener has already set the metric.
    """
    if whitened or len(set(channel_types)) <= 1:
        return data, leadfields
    types = np.asarray(channel_types)
    scale = np.ones((len(types), 1))
    for kind in set(channel_types):
        rows = types == kind
        value = np.linalg.norm(data[rows]) / rows.sum()
        if value > 0:
            scale[rows] = value
    return data / scale, [gain / scale for gain in leadfields]
