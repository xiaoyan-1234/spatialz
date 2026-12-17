import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import plotly.graph_objs as go


def synthesize_view(
    adata,
    angle_x=0,
    angle_y=0,
    angle_z=0,
    color_key="leiden",
    palette=None,
    slice_offset=0,
    slice_thickness=10,
    volume_visualization_sample_size=100000,
    save_plot=False,
    save_path="3d_plot.html",
):
    if slice_thickness < 0 or volume_visualization_sample_size < 0:
        raise ValueError((slice_thickness, volume_visualization_sample_size))
    coords = adata.obs[["x", "y", "z"]].to_numpy(dtype=float, na_value=np.nan)
    valid_mask = np.isfinite(coords).all(axis=1)
    if not valid_mask.all():
        adata = adata[valid_mask]
        coords = coords[valid_mask]
    if not len(coords):
        empty = adata.copy()
        empty.obs["x_slice"] = empty.obs["y_slice"] = np.empty(0)
        empty.obsm["spatial_slice"] = np.empty((0, 2))
        return empty

    labels = adata.obs.get(color_key)
    colors = (
        labels.astype("category").cat.codes.values if labels is not None else np.zeros(len(coords))
    )

    center = np.mean(coords, axis=0)

    theta_x = np.radians(angle_x)
    theta_y = np.radians(angle_y)
    theta_z = np.radians(angle_z)

    Rx = np.array(
        [[1, 0, 0], [0, np.cos(theta_x), -np.sin(theta_x)], [0, np.sin(theta_x), np.cos(theta_x)]]
    )

    Ry = np.array(
        [[np.cos(theta_y), 0, np.sin(theta_y)], [0, 1, 0], [-np.sin(theta_y), 0, np.cos(theta_y)]]
    )

    Rz = np.array(
        [[np.cos(theta_z), -np.sin(theta_z), 0], [np.sin(theta_z), np.cos(theta_z), 0], [0, 0, 1]]
    )

    R = Rz @ Ry @ Rx

    rotated_coords = (coords - center) @ R.T

    x_range = [rotated_coords[:, 0].min(), rotated_coords[:, 0].max()]
    y_range = [rotated_coords[:, 1].min(), rotated_coords[:, 1].max()]
    z_range = [rotated_coords[:, 2].min(), rotated_coords[:, 2].max()]

    slice_position = (z_range[0] + z_range[1]) / 2 + slice_offset

    slice_mask = np.abs(rotated_coords[:, 2] - slice_position) <= slice_thickness / 2
    slice_coords = rotated_coords[slice_mask]
    slice_adata = adata[slice_mask].copy()
    slice_adata.obs["x_slice"] = slice_coords[:, 0]
    slice_adata.obs["y_slice"] = slice_coords[:, 1]

    slice_adata.obsm["spatial_slice"] = slice_coords[:, :2]

    rng = np.random.RandomState(6666)
    if slice_adata.n_obs:
        sample_size = max(1, int(0.13 * slice_adata.n_obs))
        indices = rng.choice(slice_adata.n_obs, size=sample_size, replace=False)
        preview = slice_adata[indices].copy()
        if labels is None or not preview.obs[color_key].notna().any():
            color_key = None
        else:
            preview.obs[color_key] = preview.obs[color_key].astype("category")
        fig, ax = plt.subplots(figsize=(18, 15))
        palette = palette if palette is not None else "viridis"
        ax = sc.pl.embedding(
            preview,
            basis="spatial_slice",
            color=color_key,
            size=20,
            show=False,
            palette=palette,
            ax=ax,
            frameon=False,
        )
        ax.set_aspect("equal")
        plt.show()

    n_points = coords.shape[0]
    if n_points > volume_visualization_sample_size:
        sample_indices = np.sort(
            rng.choice(n_points, volume_visualization_sample_size, replace=False)
        )
        sampled_coords = coords[sample_indices]
        sampled_colors = colors[sample_indices]
    else:
        sampled_coords = coords
        sampled_colors = colors

    scatter = go.Scatter3d(
        x=sampled_coords[:, 0],
        y=sampled_coords[:, 1],
        z=sampled_coords[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=sampled_colors,
            colorscale="Viridis",
            opacity=0.8,
        ),
    )

    x = np.linspace(x_range[0], x_range[1], 100)
    y = np.linspace(y_range[0], y_range[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = np.ones_like(X) * slice_position

    plane_points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
    plane_points_rotated = plane_points @ R + center
    X_rotated = plane_points_rotated[:, 0].reshape(X.shape)
    Y_rotated = plane_points_rotated[:, 1].reshape(Y.shape)
    Z_rotated = plane_points_rotated[:, 2].reshape(X.shape)

    slice_plane = go.Surface(
        x=X_rotated,
        y=Y_rotated,
        z=Z_rotated,
        colorscale=[[0, "red"], [1, "red"]],
        opacity=0.3,
        showscale=False,
    )

    layout = go.Layout(
        scene=dict(
            xaxis=dict(title="X"),
            yaxis=dict(title="Y"),
            zaxis=dict(title="Z"),
            aspectratio=dict(x=1, y=1, z=1.5),
        ),
        width=1000,
        height=800,
    )

    fig = go.Figure(data=[scatter, slice_plane], layout=layout)

    if save_plot:
        fig.write_html(save_path)

    fig.show()
    return slice_adata
