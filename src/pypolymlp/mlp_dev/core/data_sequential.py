"""Functions for computing X.T @ X and X.T @ y sequentially."""

from typing import Optional

import numpy as np

from pypolymlp.core.dataset import Dataset, DatasetList
from pypolymlp.core.params import PolymlpParams
from pypolymlp.mlp_dev.core.data_utils import PolymlpDataXY
from pypolymlp.mlp_dev.core.features import compute_features
from pypolymlp.mlp_dev.core.features_attr import get_num_features
from pypolymlp.mlp_dev.core.utils import collect_observations, get_min_energy
from pypolymlp.mlp_dev.core.utils_scales import compute_scales
from pypolymlp.mlp_dev.core.utils_sequential import (
    estimate_peak_memory,
    get_auto_batch_size,
    get_batch_slice,
    sum_array,
    sum_xtx,
    symmetrize_xtx,
)
from pypolymlp.mlp_dev.core.utils_weights import apply_weights, apply_weights_overwrite


def _set_batch_size(params: PolymlpParams, n_features: int, verbose: bool = False):
    """Set batch size."""
    batch_size = params.solver_batch_size
    if batch_size is None:
        batch_size = get_auto_batch_size(
            n_features,
            use_gradient=params.solver_use_gradient,
            verbose=verbose,
        )
    return batch_size


def _set_min_energy(
    params: PolymlpParams, datasets: DatasetList, min_energy: Optional[float] = None
):
    """Set minimum energy."""
    if min_energy is None:
        min_energy = params.weight_min_energy
    if min_energy is None:
        min_energy = get_min_energy(datasets)
    return min_energy


def calc_xtx_xty(
    params: PolymlpParams,
    datasets: DatasetList,
    scales: Optional[np.ndarray] = None,
    min_energy: Optional[np.ndarray] = None,
    n_features_threshold: int = 50000,
    scale_threshold: float = 1e-10,
    verbose: bool = False,
):
    """Compute X.T @ X and X.T @ y."""
    n_features = get_num_features(params)
    batch_size = _set_batch_size(params, n_features, verbose=verbose)
    min_energy = _set_min_energy(params, datasets, min_energy=min_energy)

    data_xy = PolymlpDataXY()
    for data in datasets:
        if verbose:
            print("----- Dataset:", data.name, "-----", flush=True)
        data.sort_dft()
        n_str = len(data.structures)
        begin_ids, end_ids = get_batch_slice(n_str, batch_size)
        for begin, end in zip(begin_ids, end_ids):
            if verbose:
                print("Structures:", end, "/", n_str, flush=True)

            sliced_data = data.slice_dft(begin, end)
            data_xy = _compute_products_single_batch(
                data_xy,
                params,
                sliced_data,
                scales=scales,
                min_energy=min_energy,
                n_features_threshold=n_features_threshold,
                verbose=verbose,
            )

    if n_features > n_features_threshold:
        data_xy.xtx = symmetrize_xtx(data_xy.xtx)

    n_data = sum([len(d.energies) for d in datasets])
    scales, zero_ids = compute_scales(
        scales,
        data_xy.xe_sum,
        data_xy.xe_sq_sum,
        n_data,
        include_force=datasets.include_force,
        threshold=scale_threshold,
    )
    data_xy.xtx[zero_ids] = 0.0
    data_xy.xtx[:, zero_ids] = 0.0
    data_xy.xty[zero_ids] = 0.0

    data_xy.xtx /= scales[:, np.newaxis]
    data_xy.xtx /= scales[np.newaxis, :]
    data_xy.xty /= scales
    data_xy.scales = scales
    data_xy.min_energy = min_energy

    return data_xy


def _compute_products_single_batch(
    data_xy: PolymlpDataXY,
    params: PolymlpParams,
    dataset_sliced: Dataset,
    scales: Optional[np.ndarray] = None,
    min_energy: Optional[float] = None,
    n_features_threshold: int = 50000,
    verbose: bool = False,
):
    """Compute X.T @ X and X.T @ y for a single batch."""
    use_auto_weight = params.use_auto_weight
    weight_force = params.weight_force
    weight_stress = params.weight_stress

    features = compute_features(params, datasets=dataset_sliced, verbose=verbose)
    x = features.x
    first_indices = features.first_indices[0]
    n_data, n_features = x.shape

    if verbose:
        peak = estimate_peak_memory(
            n_data,
            n_features,
            n_features_threshold,
            use_gradient=params.solver_use_gradient,
        )
        prefix = " Estimated peak memory allocation (X.T @ X, X):"
        print(prefix, np.round(peak, 2), "(GB)", flush=True)

    if scales is None:
        ne, _, _ = features.n_data
        xe = x[:ne]
        data_xy.xe_sum = sum_array(data_xy.xe_sum, np.sum(xe, axis=0))
        data_xy.xe_sq_sum = sum_array(data_xy.xe_sq_sum, np.sum(np.square(xe), axis=0))

    y = collect_observations(dataset_sliced, n_data, first_indices)
    x, y, w = apply_weights(
        x,
        y,
        dataset=dataset_sliced,
        first_indices=first_indices,
        use_auto_weight=use_auto_weight,
        weight_force=weight_force,
        weight_stress=weight_stress,
        min_e=min_energy,
    )

    data_xy.xtx = sum_xtx(
        data_xy.xtx,
        x,
        n_features_threshold=n_features_threshold,
        verbose=verbose,
    )
    data_xy.xty = sum_array(data_xy.xty, x.T @ y)
    data_xy.y_sq_norm += y @ y
    data_xy.sum_sqrt_weights += np.sum(np.square(w))
    data_xy.total_n_data += n_data
    data_xy.cumulative_n_features = features.cumulative_n_features

    return data_xy


def compute_features_single_batch(
    params: PolymlpParams,
    dataset_sliced: Dataset,
    verbose: bool = False,
):
    """Compute X for a single batch."""
    weight_force = params.weight_force
    weight_stress = params.weight_stress
    features = compute_features(
        params,
        datasets=dataset_sliced,
        verbose=verbose,
    )
    x = features.x

    first_indices = features.first_indices[0]
    n_data, _ = x.shape
    y = np.zeros(n_data)
    x_w, y_w, _ = apply_weights_overwrite(
        x.copy(),
        y.copy(),
        np.ones(n_data),
        dataset_sliced,
        first_indices,
        weight_force=weight_force,
        weight_stress=weight_stress,
    )
    x_w2, _, _ = apply_weights_overwrite(
        x_w.copy(),
        y_w.copy(),
        np.ones(n_data),
        dataset_sliced,
        first_indices,
        weight_force=weight_force,
        weight_stress=weight_stress,
    )
    return x, x_w, x_w2, y_w, first_indices
