"""Fuse COLMAP and DA3 point clouds expressed in the same reconstruction frame."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree


def fuse(colmap_xyz, colmap_rgb, da3_xyz, da3_rgb, camera_centers):
    """Keep all COLMAP points, and adapt the DA3 supplement to COLMAP support."""
    colmap_valid = np.isfinite(colmap_xyz).all(axis=1)
    da3_valid = np.isfinite(da3_xyz).all(axis=1)
    colmap_xyz, colmap_rgb = colmap_xyz[colmap_valid], colmap_rgb[colmap_valid]
    da3_xyz, da3_rgb = da3_xyz[da3_valid], da3_rgb[da3_valid]
    if len(colmap_xyz) and len(da3_xyz):
        camera_distance = cKDTree(camera_centers).query(da3_xyz, workers=4)[0]
        surface_distance = cKDTree(colmap_xyz).query(da3_xyz, workers=4)[0]
        # Ratios are invariant to the arbitrary scale of a COLMAP reconstruction.
        support_fraction = np.mean(surface_distance <= 0.02 * camera_distance)
        if support_fraction >= 0.5:
            selected = surface_distance <= 0.01 * camera_distance
            da3_xyz, da3_rgb = da3_xyz[selected], da3_rgb[selected]
            mode = "near_colmap"
        else:
            mode = "full_da3"
    else:
        support_fraction = 0.0
        mode = "full_da3" if len(da3_xyz) else "colmap"
    xyz = np.concatenate((colmap_xyz, da3_xyz))
    rgb = np.concatenate((colmap_rgb, da3_rgb))
    return xyz, rgb, mode, float(support_fraction)


def load_cloud(path):
    from plyfile import PlyData

    vertices = PlyData.read(path)["vertex"].data
    xyz = np.column_stack([vertices[name] for name in ("x", "y", "z")])
    rgb = np.column_stack([vertices[name] for name in ("red", "green", "blue")])
    return xyz, rgb


def write_cloud(path, xyz, rgb):
    from plyfile import PlyData, PlyElement

    dtype = [(name, "<f4") for name in ("x", "y", "z")]
    dtype += [(name, "u1") for name in ("red", "green", "blue")]
    vertices = np.empty(len(xyz), dtype=dtype)
    for name, values in zip(vertices.dtype.names, (*xyz.T, *rgb.T)):
        vertices[name] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="hybrid-", dir=path.parent) as folder:
        partial = Path(folder) / path.name
        PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(partial)
        partial.replace(path)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("colmap_cloud", type=Path)
    parser.add_argument("da3_cloud", type=Path)
    parser.add_argument("camera_model", type=Path, help="COLMAP model for the common coordinate frame")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    import pycolmap

    model = pycolmap.Reconstruction(args.camera_model)
    centers = np.stack([image.projection_center() for image in model.images.values() if image.has_pose])
    xyz, rgb, mode, support = fuse(*load_cloud(args.colmap_cloud), *load_cloud(args.da3_cloud), centers)
    write_cloud(args.output, xyz, rgb)
    print(f"Saved {len(xyz):,} points to {args.output} ({mode}; COLMAP support {support:.1%})")


if __name__ == "__main__":
    main()
