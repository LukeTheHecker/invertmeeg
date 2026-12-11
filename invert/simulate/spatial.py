import numpy as np
from scipy.sparse import csr_matrix, eye, vstack
from scipy.sparse.csgraph import laplacian

from ..util import build_source_adjacency


def build_adjacency(forward, verbose=0):
    """Build sparse adjacency matrix from an MNE forward solution.

    Parameters
    ----------
    forward : dict
        MNE forward solution object.
    verbose : int
        Verbosity level.

    Returns
    -------
    adjacency : csr_matrix
        Sparse adjacency matrix.
    """
    return build_source_adjacency(forward["src"], verbose=verbose)


def build_spatial_basis(
    adjacency,
    n_dipoles,
    min_order,
    max_order,
    diffusion_smoothing=True,
    diffusion_parameter=0.1,
    return_dense=True,
):
    """Build multi-order spatial basis from adjacency matrix.

    Parameters
    ----------
    adjacency : csr_matrix
        Sparse adjacency matrix.
    n_dipoles : int
        Number of dipoles (source space size).
    min_order : int
        Minimum smoothing order to include.
    max_order : int
        Maximum smoothing order (exclusive).
    diffusion_smoothing : bool
        Whether to use diffusion smoothing (True) or absolute Laplacian (False).
    diffusion_parameter : float
        Diffusion parameter alpha for smoothing.

    Returns
    -------
    sources : csr_matrix
        Stacked spatial basis (sparse).
    sources_dense : ndarray
        Dense version for fast indexing.
    gradient : csr_matrix
        The gradient/smoothing operator.
    """
    if diffusion_smoothing:
        gradient = eye(n_dipoles, format="csr") - diffusion_parameter * laplacian(
            adjacency
        )
    else:
        gradient = abs(laplacian(adjacency))

    gradient = csr_matrix(gradient)

    # Build multi-order source basis using iterative sparse multiplication
    last_block = csr_matrix(eye(n_dipoles, format="csr"))
    blocks = [last_block]

    for _i in range(1, max_order):
        last_block = last_block @ gradient

        # Normalize each column (with guard against zero max)
        row_maxes = last_block.max(axis=0).toarray().flatten()
        row_maxes[row_maxes == 0] = 1.0
        last_block = last_block / row_maxes[np.newaxis]

        blocks.append(last_block)

    sources = vstack(blocks[min_order:], format="csr")
    sources_dense = sources.toarray() if return_dense else None

    return sources, sources_dense, gradient


def sample_oriented_gain(forward, rng):
    """Sample an isotropic physical direction per site and express it in the local basis."""
    n = forward["nsource"]
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    basis = forward["source_nn"].reshape(n, 3, 3)
    components = np.einsum("nij,nj->ni", basis, directions)
    blocks = forward["sol"]["data"].reshape(-1, n, 3)
    return np.einsum("cni,ni->cn", blocks, components), directions
