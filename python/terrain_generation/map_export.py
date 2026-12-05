"""Export Unity map inputs from a registered photo reconstruction.

The ground is estimated from camera poses and the reconstructed cloud. The
remaining surface is meshed only where there is nearby point support.
"""

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
import pymeshlab
from PIL import Image
from plyfile import PlyData
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.spatial import cKDTree


def read_cloud(path, cameras):
    data = PlyData.read(path)["vertex"].data
    points = np.column_stack([data[name] for name in ("x", "y", "z")]).astype(float)
    colors = np.column_stack([data[name] for name in ("red", "green", "blue")])
    valid = np.isfinite(points).all(axis=1)
    if valid.sum() < 500:
        raise ValueError("At least 500 finite points are needed for map generation.")
    if {"nx", "ny", "nz"}.issubset(data.dtype.names):
        normals = np.column_stack([data[name] for name in ("nx", "ny", "nz")]).astype(float)
        length = np.linalg.norm(normals, axis=1)
        keep = valid & (length > .5) & (length < 2)
        if keep.sum() >= 500:
            return points[keep], normals[keep] / length[keep, None], colors[keep]

    points, colors = points[valid], colors[valid]
    camera_tree = cKDTree(cameras)
    distance = np.median(camera_tree.query(points[::100], workers=4)[0])
    if distance <= 0:
        raise ValueError("Could not estimate point spacing from the registered cameras.")
    origin = points.min(axis=0)
    bins = np.floor((points - origin) / (distance * .005)).astype(np.int64)
    _, selected = np.unique(bins, axis=0, return_index=True)
    points, colors = points[selected], colors[selected]
    if len(points) < 500:
        raise ValueError("Point cloud does not have enough spatial coverage for map generation.")
    tree = cKDTree(points)
    normals = np.empty_like(points)
    for start in range(0, len(points), 32768):
        batch = points[start:start + 32768]
        neighbors = tree.query(batch, k=16, workers=4)[1]
        centered = points[neighbors]
        centered -= centered.mean(axis=1, keepdims=True)
        covariances = centered.transpose(0, 2, 1) @ centered
        normal = np.linalg.eigh(covariances)[1][:, :, 0]
        nearest = camera_tree.query(batch, workers=4)[1]
        normal *= np.where(np.einsum("ij,ij->i", normal, cameras[nearest] - batch) >= 0, 1, -1)[:, None]
        normals[start:start + len(batch)] = normal
    return points, normals, colors


def estimate_ground(points, normals, cameras, camera_up):
    horizontal = np.abs(normals @ camera_up) >= .8
    rng = np.random.default_rng(0)
    indices = np.flatnonzero(horizontal)
    if len(indices) < 500:
        raise ValueError("Too few approximately horizontal reconstructed points for Terrain.")
    subset = rng.choice(indices, min(16000, len(indices)), replace=False)
    xyz = points[subset]
    scale = np.linalg.norm(np.quantile(points, .9, axis=0) - np.quantile(points, .1, axis=0))
    tolerance = .006 * scale
    triples = xyz[rng.integers(len(xyz), size=(1000, 3))]
    directions = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    length = np.linalg.norm(directions, axis=1)
    valid = (length > 1e-9) & (np.abs(directions @ camera_up) > .8 * length)
    direction = directions[valid] / length[valid, None]
    direction *= np.where(direction @ camera_up >= 0, 1, -1)[:, None]
    offsets = np.einsum("ij,ij->i", triples[valid, 0], direction)
    below = np.mean(cameras @ direction.T - offsets > 3 * tolerance, axis=0) >= .8
    direction, offsets = direction[below], offsets[below]
    if not len(direction):
        raise ValueError("Could not find a supported surface below the registered cameras.")
    best = (0, 0)
    for start in range(0, len(direction), 64):
        sl = slice(start, start + 64)
        counts = (np.abs(xyz @ direction[sl].T - offsets[sl]) < tolerance).sum(axis=0)
        i = int(np.argmax(counts))
        best = max(best, (int(counts[i]), start + i))
    _, i = best
    mask = np.abs(xyz @ direction[i] - offsets[i]) < tolerance
    if mask.sum() < 500:
        raise ValueError("Ground estimates have insufficient 3D support.")
    center = xyz[mask].mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xyz[mask].T))
    up = axes[:, 0]
    if up @ camera_up < 0:
        up = -up
    return center, up


def map_frame(poses, cameras, points, normals):
    rough_up = np.median(-poses[:, 1, :3], axis=0)
    rough_up /= np.linalg.norm(rough_up)
    ground, up = estimate_ground(points, normals, cameras, rough_up)
    height = (cameras - ground) @ up
    scale = 1.65 / np.median(height)
    view = int(np.argmin(np.linalg.norm(cameras - np.median(cameras, axis=0), axis=1)))
    look = poses[view, 2, :3].copy()
    look -= up * (look @ up)
    look /= np.linalg.norm(look)
    basis = np.column_stack((np.cross(look, up), up, look))
    origin = cameras[view] - height[view] * up
    return (points - origin) @ basis * scale, normals @ basis, scale


def make_ground(points, normals, colors, output):
    level = (np.abs(normals[:, 1]) > .72) & (points[:, 1] > -.32) & (points[:, 1] < .65)
    floor, rgb = points[level], colors[level]
    resolution = 257
    cells = resolution - 1
    low, high = np.quantile(floor[:, [0, 2]], [.012, .988], axis=0)
    area = high - low
    uv = (floor[:, [0, 2]] - low) / area
    good = ((uv >= 0) & (uv < 1)).all(axis=1)
    x, z = np.floor(uv[good] * cells).astype(int).T
    key = z * cells + x
    count = np.bincount(key, minlength=cells*cells).reshape(cells, cells)
    known = count > 0
    height = np.bincount(key, weights=floor[good, 1], minlength=cells*cells).reshape(cells, cells)
    mean_height = gaussian_filter(height, 1.2) / np.maximum(gaussian_filter(count.astype(float), 1.2), 1e-10)
    distances, nearest = distance_transform_edt(~known, sampling=area[::-1]/cells, return_indices=True)
    components, _ = label(distances <= .26)
    counts = np.bincount(components.ravel())[1:]
    if not len(counts):
        raise ValueError("No connected ground could be detected.")
    present = components == counts.argmax() + 1
    row, col = np.nonzero(present)
    coords = low + (np.column_stack((col, row)) + .5) / cells * area
    seed = coords[np.argmin(np.linalg.norm(coords, axis=1))]
    edges = np.indices((resolution, resolution), dtype=float) - .5
    smoothed = map_coordinates(mean_height[tuple(nearest)], edges, order=1, mode="nearest")
    y0 = float(smoothed.min() - .05)
    dy = float(smoothed.max() - y0 + .05)
    with (output / "ground.bytes").open("wb") as file:
        file.write(struct.pack("<i", resolution))
        np.asarray((smoothed-y0)/dy, dtype="<f4").tofile(file)
        present.astype(np.uint8).tofile(file)
    ground_rgb = np.zeros((cells, cells, 3), dtype=np.uint8)
    for channel in range(3):
        sums = np.bincount(key, weights=rgb[good, channel], minlength=cells*cells).reshape(cells, cells)
        values = (sums / np.maximum(count, 1))[tuple(nearest)]
        ground_rgb[:, :, channel] = values.clip(0, 255).astype(np.uint8)
    Image.fromarray(np.flipud(ground_rgb)).resize((1024, 1024), Image.Resampling.BICUBIC).save(
        output / "ground.jpg", quality=92,
    )
    terrain = {"origin": [low[0], y0, low[1]], "size": [area[0], dy, area[1]], "spawn": seed.tolist()}
    return terrain, present, smoothed, len(floor)


def mesh_surface(points, normals, colors, output, terrain, present, height):
    tree = cKDTree(points)
    spacing = np.median(tree.query(points[::15], k=7, workers=4)[0][:, -1])
    local = tree.query(points, k=7, workers=4)[0][:, -1] <= 4 * spacing
    xyz = points[local]
    tree = cKDTree(xyz)
    session = pymeshlab.MeshSet()
    session.add_mesh(pymeshlab.Mesh(vertex_matrix=xyz, v_normals_matrix=normals[local],
                                    v_color_matrix=np.column_stack((colors[local]/255, np.ones(len(xyz))))))
    session.generate_surface_reconstruction_screened_poisson(depth=9, samplespernode=1.5, pointweight=4, threads=4)
    surface = session.current_mesh()
    verts = np.asarray(surface.vertex_matrix())
    faces = np.asarray(surface.face_matrix())
    supported = tree.query(verts, workers=4)[0] <= max(.07, 4 * spacing)
    faces = faces[supported[faces].all(axis=1)]
    centers = verts[faces].mean(axis=1)
    origin, size = np.asarray(terrain["origin"]), np.asarray(terrain["size"])
    uv = (centers[:, [0, 2]] - origin[[0, 2]]) / size[[0, 2]]
    within = np.flatnonzero(((uv >= 0) & (uv < 1)).all(axis=1))
    coords = uv[within] * len(present)
    x, z = coords.astype(int).T
    ground = map_coordinates(height, coords[:, ::-1].T, order=1)
    keep = np.ones(len(faces), dtype=bool)
    overlap = present[z, x] & (np.abs(centers[within, 1] - ground) < .10)
    keep[within[overlap]] = False
    used, mapped = np.unique(faces[keep].ravel(), return_inverse=True)
    if not len(mapped):
        raise ValueError("No supported detail mesh could be generated from the cloud.")
    colors = np.rint(surface.vertex_color_matrix()[used, :3].clip(0, 1) * 255).astype(np.uint8)
    with (output / "detail.bytes").open("wb") as file:
        file.write(struct.pack("<ii", len(used), len(mapped)))
        np.asarray(verts[used], dtype="<f4").tofile(file)
        colors.tofile(file)
        np.asarray(mapped, dtype="<i4").tofile(file)
    return len(mapped) // 3


def export(sparse, cloud_path, output):
    model = pycolmap.Reconstruction(sparse)
    views = [view for view in model.images.values() if view.has_pose]
    poses = np.stack([view.cam_from_world().matrix() for view in views])
    cameras = np.stack([view.projection_center() for view in views])
    points, normals, colors = read_cloud(cloud_path, cameras)
    points, normals, scale = map_frame(poses, cameras, points, normals)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".map-", dir=output.parent) as folder:
        stage = Path(folder)
        terrain, present, height, floor_count = make_ground(points, normals, colors, stage)
        face_count = mesh_surface(points, normals, colors, stage, terrain, present, height)
        report = {"input_vertices": len(points), "floor_candidates": floor_count,
                  "ground_cells": int(present.sum()), "mesh_faces": face_count, "meters_per_unit_assumed": scale}
        (stage / "map.json").write_text(json.dumps({"terrain": terrain, "report": report}, indent=2), encoding="utf-8")
        output.mkdir(exist_ok=True)
        for name in ("ground.bytes", "ground.jpg", "detail.bytes", "map.json"):
            (stage / name).replace(output / name)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("sparse", "cloud", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    export(args.sparse, args.cloud, args.output)
