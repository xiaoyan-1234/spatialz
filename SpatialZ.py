from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import MENDER
import numpy as np
import ot
import pandas as pd
import torch
from anndata import AnnData, concat
from scipy.spatial import cKDTree
from scipy.special import softmax
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from tqdm import tqdm


def _coordinates(left, right, alpha, n_cell, lr, steps, projections, seed, device):
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    n_left = int(n_cell * alpha)
    initial = np.vstack(
        [
            left[np.linspace(0, len(left) - 1, n_left, dtype=int)],
            right[np.linspace(0, len(right) - 1, n_cell - n_left, dtype=int)],
        ]
    ).astype(np.float32)
    refs = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in (left, right)]
    points = torch.tensor(initial, device=device, requires_grad=True)

    def loss(x, generator):
        return sum(
            w * ot.sliced_wasserstein_distance(x, ref, n_projections=projections, seed=generator)
            for w, ref in zip((alpha, 1 - alpha), refs)
        )

    generator = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        loss(points, generator).backward()
        with torch.no_grad():
            points -= points.grad * lr
            points.grad.zero_()

    xy = points.detach().cpu().numpy()
    if not np.isfinite(xy).all():
        raise FloatingPointError("spatial")
    displacement = np.linalg.norm(xy - initial, axis=1)
    tree = cKDTree(np.vstack([left, right]).astype(np.float32))

    def score(x):
        g = torch.Generator(device=device).manual_seed(seed + 1)
        return sum(
            w * ot.sliced_wasserstein_distance(x, ref, n_projections=projections, seed=g).item()
            for w, ref in zip((alpha, 1 - alpha), refs)
        )

    return xy, dict(
        lr=float(lr),
        seed=int(seed),
        alpha=float(alpha),
        changed_fraction=float(np.mean(displacement > 0)),
        median_displacement=float(np.median(displacement)),
        reference_xy_fraction=float(np.mean(tree.query(xy)[0] == 0)),
        swd_initial=score(torch.as_tensor(initial, device=device)),
        swd_final=score(points.detach()),
    )


def _assign_labels(left, right, query, key, k, extra):
    xy = query.obsm["spatial"]
    neighbors = [
        NearestNeighbors(n_neighbors=min(k, len(ref))).fit(ref.obsm["spatial"]).kneighbors(xy)
        for ref in (left, right)
    ]
    (d1, i1), (d2, i2) = neighbors
    distances = np.hstack([d1, d2])
    indices = np.hstack([i1, i2 + len(left)])
    columns = list(dict.fromkeys([key, *(extra or [])]))
    obs = pd.concat([ref.obs[columns] for ref in (left, right)], ignore_index=True)
    labels = obs[key].to_numpy()
    closest = distances.argmin(axis=1)
    if k == 1:
        votes = np.flatnonzero(d1[:, 0] == d2[:, 0])
    else:
        votes = range(len(query))
    for row in votes:
        types = labels[indices[row]]
        dist = distances[row]
        weights = pd.Series(1 / (dist + 0.1), index=types)
        winner = weights.groupby(level=0).sum().idxmax()
        closest[row] = np.where(types == winner, dist, np.inf).argmin()
    selected = indices[np.arange(len(query)), closest]
    for column in columns:
        query.obs[column] = obs[column].to_numpy()[selected]


def perform_microenv_measure(
    adata1, adata2, adata3, cell_type_key, scale=6, radius=15, micro_env_key="mender"
):
    sections = (adata1, adata2, adata3)
    data = concat(sections, label="temp_slice_id", index_unique="-")
    data.obs[cell_type_key] = data.obs[cell_type_key].astype("category")
    model = MENDER.MENDER(data, batch_obs="temp_slice_id", ct_obs=cell_type_key, random_seed=0)
    model.prepare()
    model.set_MENDER_para(n_scales=scale, nn_mode="radius", nn_para=radius)
    with redirect_stdout(StringIO()):
        model.run_representation_mp(len(sections))
    env = model.adata_MENDER.X
    start = 0
    for section in sections:
        section.obsm[micro_env_key] = env[start : start + len(section)].copy()
        start += len(section)
    return sections


def _same_type_neighbors(reference, query, cell_type_key, k_sam):
    types = reference.obs[cell_type_key].to_numpy()
    labels = query.obs[cell_type_key].to_numpy()
    neighbors = [None] * len(query)
    for label in pd.unique(labels):
        rows = np.flatnonzero(types == label)
        if not len(rows):
            raise ValueError((cell_type_key, label))
        q = np.flatnonzero(labels == label)
        tree = cKDTree(reference.obsm["spatial"][rows])
        k = min(k_sam, len(rows))
        indices = tree.query(query.obsm["spatial"][q], k=k)[1].reshape(len(q), k)
        for i, ids in zip(q, rows[indices]):
            neighbors[i] = ids
    return neighbors


def _reference(sections, query, key, k):
    if k < 1:
        raise ValueError("k_sam")
    if not all(s.var_names.equals(query.var_names) for s in sections):
        raise ValueError("var_names")
    ref = concat(sections, index_unique="-")
    neighbors = _same_type_neighbors(ref, query, key, k)
    query.obs["n_donors"] = [len(ids) for ids in neighbors]
    return ref, neighbors


def synthesize_gene_expression(
    reference_adatas, query_adata, cell_type_key, k_sam, micro_env_key, Beta, seed=42
):
    ref, neighbors = _reference(reference_adatas, query_adata, cell_type_key, k_sam)
    ref_env = normalize(np.asarray(ref.obsm[micro_env_key], dtype=float))
    query_env = normalize(np.asarray(query_adata.obsm[micro_env_key], dtype=float))
    rng = np.random.RandomState(seed)
    genes = np.arange(query_adata.n_vars)
    for i, ids in enumerate(neighbors):
        weights = softmax(Beta * (ref_env[ids] @ query_env[i]))
        donors = rng.choice(ids, size=query_adata.n_vars, p=weights)
        query_adata.X[i] = np.asarray(ref.X[donors, genes]).ravel()
    return query_adata


def synthesize_gene_expression_fast(reference_adatas, query_adata, cell_type_key, k_sam):
    ref, neighbors = _reference(reference_adatas, query_adata, cell_type_key, k_sam)
    for i, ids in enumerate(neighbors):
        query_adata.X[i] = np.asarray(ref.X[ids].mean(axis=0)).ravel()
    return query_adata


def Generate_spatialz(
    adata1,
    adata2,
    adata1_id="above",
    adata2_id="below",
    alpha=0.5,
    device="auto",
    n_cell=None,
    k_neighbors=1,
    n_mag=1.0,
    lr=1e5,
    nb_iter_max=3000,
    seed=42,
    num_projections=80,
    cell_type_key="cell_type",
    syn_mode="default",
    k_sam=3,
    micro_env_key="mender",
    Beta=100,
    add_obs_list=None,
    verbose=True,
):
    if not 0 <= alpha <= 1 or k_neighbors < 1 or k_sam < 1:
        raise ValueError((alpha, k_neighbors, k_sam))
    if syn_mode not in ("default", "fast"):
        raise ValueError(syn_mode)
    if not adata1.var_names.equals(adata2.var_names):
        raise ValueError("var_names")
    for ref in (adata1, adata2):
        if not len(ref) or ref.obs[cell_type_key].isna().any():
            raise ValueError(cell_type_key)
        if (
            ref.obsm["spatial"].shape != (len(ref), 2)
            or not np.isfinite(ref.obsm["spatial"]).all()
        ):
            raise ValueError("spatial")
    if n_cell is None:
        n_cell = int((alpha * len(adata1) + (1 - alpha) * len(adata2)) * n_mag)
    if n_cell < 1 or nb_iter_max < 0 or num_projections < 1:
        raise ValueError((n_cell, nb_iter_max, num_projections))
    xy, stats = _coordinates(
        adata1.obsm["spatial"],
        adata2.obsm["spatial"],
        alpha,
        n_cell,
        lr,
        nb_iter_max,
        num_projections,
        seed,
        device,
    )
    query = AnnData(
        np.zeros((n_cell, adata1.n_vars), dtype=np.float32),
        var=pd.DataFrame(index=adata1.var_names),
    )
    query.obsm["spatial"] = xy
    query.uns["spatialz"] = stats
    if verbose:
        print(stats)
    _assign_labels(adata1, adata2, query, cell_type_key, k_neighbors, add_obs_list)
    if syn_mode == "fast":
        return synthesize_gene_expression_fast([adata1, adata2], query, cell_type_key, k_sam)

    left, right, query = perform_microenv_measure(
        adata1.copy(), adata2.copy(), query, cell_type_key, micro_env_key=micro_env_key
    )
    return synthesize_gene_expression(
        [left, right], query, cell_type_key, k_sam, micro_env_key, Beta, seed
    )


def _interpolate(left, right, first, last, count, **options):
    for i in range(1, count + 1):
        section = Generate_spatialz(left, right, first, last, alpha=1 - i / (count + 1), **options)
        section.obs["slice_id"] = f"{first}-{last}-{i}"
        section.obs["data_type"] = "synthetic"
        yield section


def _real(adata, section_id):
    section = adata.copy()
    section.obs["slice_id"] = str(section_id)
    section.obs["data_type"] = "real"
    return section


def _stack(sections):
    ids = [s.obs["slice_id"].iloc[0] for s in sections]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("slice_id")
    result = concat(
        sections, label="slice_id", keys=ids, index_unique="-", join="outer", merge="same"
    )
    for key in list(result.obsm):
        if not all(key in s.obsm for s in sections):
            del result.obsm[key]
    return result


def Generate_multiple_spatialz(
    adata1,
    adata2,
    num_sim,
    adata1_id="above",
    adata2_id="below",
    device="auto",
    n_cell=None,
    n_mag=1.0,
    lr=1e5,
    nb_iter_max=3000,
    seed=42,
    num_projections=80,
    cell_type_key="cell_type",
    syn_mode="default",
    k_sam=3,
    micro_env_key="mender",
    Beta=100,
    add_obs_list=None,
    verbose=True,
    include_raw=True,
):
    if num_sim < 0:
        raise ValueError(num_sim)
    sections = [_real(adata1, adata1_id)] if include_raw else []
    sections.extend(
        _interpolate(
            adata1,
            adata2,
            adata1_id,
            adata2_id,
            num_sim,
            device=device,
            n_cell=n_cell,
            n_mag=n_mag,
            lr=lr,
            nb_iter_max=nb_iter_max,
            seed=seed,
            num_projections=num_projections,
            cell_type_key=cell_type_key,
            syn_mode=syn_mode,
            k_sam=k_sam,
            micro_env_key=micro_env_key,
            Beta=Beta,
            add_obs_list=add_obs_list,
            verbose=verbose,
        )
    )
    if include_raw:
        sections.append(_real(adata2, adata2_id))
    return _stack(sections)


def Generate_multiple_slices(
    adata_list,
    num_sim_list,
    adatas_id_list,
    save_path,
    device="auto",
    n_cell=None,
    n_mag=1.0,
    lr=1e3,
    nb_iter_max=3000,
    seed=42,
    num_projections=80,
    cell_type_key="cell_type",
    syn_mode="default",
    k_sam=3,
    micro_env_key="mender",
    Beta=100,
    add_obs_list=None,
    verbose=True,
    include_raw=True,
):
    ids = list(map(str, adatas_id_list))
    if len(adata_list) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("adatas_id_list")
    if len(num_sim_list) != len(ids) - 1 or any(n < 0 for n in num_sim_list):
        raise ValueError("num_sim_list")
    path = Path(save_path)
    path.mkdir(parents=True, exist_ok=True)
    sections = []
    if include_raw:
        for data, name in zip(adata_list, ids):
            section = _real(data, name)
            section.write_h5ad(path / f"{name}_raw.h5ad")
            sections.append(section)
    for i, count in enumerate(tqdm(num_sim_list, disable=not verbose)):
        for section in _interpolate(
            adata_list[i],
            adata_list[i + 1],
            ids[i],
            ids[i + 1],
            count,
            device=device,
            n_cell=n_cell,
            n_mag=n_mag,
            lr=lr,
            nb_iter_max=nb_iter_max,
            seed=seed,
            num_projections=num_projections,
            cell_type_key=cell_type_key,
            syn_mode=syn_mode,
            k_sam=k_sam,
            micro_env_key=micro_env_key,
            Beta=Beta,
            add_obs_list=add_obs_list,
            verbose=verbose,
        ):
            name = section.obs["slice_id"].iloc[0]
            section.write_h5ad(path / f"{name}.h5ad")
            sections.append(section)
    return _stack(sections)
