"""Run DA3 on arbitrary registered photos and combine it with COLMAP."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pycolmap

from .da3_hybrid_fusion import fuse, load_cloud, write_cloud


MODEL = "depth-anything/DA3-LARGE"
REVISION = "c54c26b16ec04d218e8d584ecf4bce082a9fcc20"
RESOLUTION = 504
DEPTH_TOLERANCE = .015


def bounded_attention(query, key, value, *, attn_mask=None, dropout_p=0.0):
    import torch

    # Split query rows only. Every row still attends to every key across all views.
    rows = query.shape[-2]
    score_columns = query.shape[0] * query.shape[1] * key.shape[-2]
    block_rows = max(1, (32 * 1024**2) // score_columns)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    if rows <= block_rows:
        return sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p)

    outputs = []
    for start in range(0, rows, block_rows):
        stop = min(start + block_rows, rows)
        mask = attn_mask
        if attn_mask is not None and attn_mask.shape[-2] != 1:
            mask = attn_mask[..., start:stop, :]
        outputs.append(sdpa(query[..., start:stop, :], key, value,
                            attn_mask=mask, dropout_p=dropout_p))
    return torch.cat(outputs, dim=-2)


def project(points, intrinsic, extrinsic):
    camera_points = points @ extrinsic[:, :3].T + extrinsic[:, 3]
    pixels = camera_points @ intrinsic.T
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = pixels[:, :2] / pixels[:, 2, None]
    return xy, camera_points[:, 2]


def unproject(xy, depth, intrinsic, extrinsic):
    rays = np.column_stack((xy, np.ones(len(xy), dtype=np.float32))) @ np.linalg.inv(intrinsic).T
    return (rays * depth[:, None] - extrinsic[:, 3]) @ extrinsic[:, :3]


def agreement_errors(index, points, xy, depths, intrinsics, extrinsics, depth_limits):
    errors = np.full(len(points), np.inf)
    height, width = depths[index].shape
    for other in range(len(depths)):
        if other == index:
            continue
        remaining = np.flatnonzero(errors > depth_limits[0])
        if not len(remaining):
            break
        projected, z = project(points[remaining], intrinsics[other], extrinsics[other])
        x, y = projected.T
        inside = (z > 0) & (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
        if not inside.any():
            continue
        candidates = remaining[inside]
        src_xy = projected[inside]
        # OpenCV limits remap dimensions, so use direct bilinear sampling at the projected pixels.
        x, y = src_xy.T
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        dx, dy = x - x0, y - y0
        source = depths[other]
        sampled = ((1 - dy) * ((1 - dx) * source[y0, x0] + dx * source[y0, x0 + 1])
                   + dy * ((1 - dx) * source[y0 + 1, x0] + dx * source[y0 + 1, x0 + 1]))
        relative_error = np.abs(sampled - z[inside]) / z[inside]
        close = np.isfinite(sampled) & (sampled > 0) & (relative_error <= depth_limits[-1])
        world = unproject(src_xy[close], sampled[close], intrinsics[other], extrinsics[other])
        back, _ = project(world, intrinsics[index], extrinsics[index])
        agree = np.linalg.norm(xy[candidates[close]] - back, axis=1) <= 1.0
        indices = candidates[close][agree]
        errors[indices] = np.minimum(errors[indices], relative_error[close][agree])
    return errors


def registered_inputs(dense):
    model = pycolmap.Reconstruction(dense / "sparse")
    views = sorted((view for view in model.images.values() if view.has_pose), key=lambda view: view.name)
    photos = [str(dense / "images" / view.name) for view in views]
    intrinsics = np.stack([model.cameras[view.camera_id].calibration_matrix() for view in views]).astype(np.float32)
    extrinsics = np.tile(np.eye(4, dtype=np.float32), (len(views), 1, 1))
    extrinsics[:, :3] = np.stack([view.cam_from_world().matrix() for view in views])
    centers = np.stack([view.projection_center() for view in views])
    return photos, intrinsics, extrinsics, centers


def save_predictions(path, photos, intrinsics, extrinsics):
    try:
        import torch
        from depth_anything_3.api import DepthAnything3
        from depth_anything_3.model.dinov2.layers import attention as dino_attention
    except ModuleNotFoundError as error:
        raise RuntimeError(f"Hybrid mode needs the DA3 setup in README.md. Missing module: {error.name}.") from error

    if not torch.cuda.is_available():
        raise RuntimeError("DA3 requires CUDA. Use a CUDA workstation or the COLMAP method.")
    print(f"Estimating depth for {len(photos)} photos with DA3", flush=True)
    model = DepthAnything3.from_pretrained(MODEL, revision=REVISION).to("cuda").eval()
    attention = SimpleNamespace(scaled_dot_product_attention=bounded_attention)
    with patch.object(dino_attention, "F", attention):
        prediction = model.inference(photos, extrinsics=extrinsics, intrinsics=intrinsics,
                                     align_to_input_ext_scale=True, process_res=RESOLUTION)
    with TemporaryDirectory(prefix="da3-", dir=path.parent) as directory:
        partial = Path(directory) / path.name
        np.savez(partial, depth=prediction.depth, images=prediction.processed_images,
                 intrinsics=prediction.intrinsics, extrinsics=prediction.extrinsics)
        partial.replace(path)


def depth_cloud(depths, images, intrinsics, extrinsics):
    points, colors = [], []
    for index, depth in enumerate(depths):
        y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
        xy = np.column_stack((x, y)).astype(np.float32)
        xyz = unproject(xy, depth[y, x], intrinsics[index], extrinsics[index])
        errors = agreement_errors(index, xyz, xy, depths, intrinsics, extrinsics, (DEPTH_TOLERANCE,))
        keep = errors <= DEPTH_TOLERANCE
        points.append(xyz[keep])
        colors.append(images[index, y[keep], x[keep]])
        print(f"Verified DA3 depth for photo {index + 1}/{len(depths)}", flush=True)
    return np.concatenate(points), np.concatenate(colors)


def hybrid_cloud(work, colmap_path):
    target = work / "hybrid.ply"
    if target.is_file():
        print(f"Reusing {target}", flush=True)
        return target
    photos, intrinsics, extrinsics, centers = registered_inputs(work / "dense")
    cached = work / "da3_depths.npz"
    if not cached.is_file():
        save_predictions(cached, photos, intrinsics, extrinsics)
    with np.load(cached) as result:
        if not np.allclose(result["extrinsics"], extrinsics[:, :3], rtol=1e-5, atol=1e-6):
            raise ValueError("The saved DA3 depths use a different camera model or photo order.")
        da3 = depth_cloud(result["depth"].astype(np.float32), result["images"],
                          result["intrinsics"], result["extrinsics"])
    xyz, rgb, mode, support = fuse(*load_cloud(colmap_path), *da3, centers)
    write_cloud(target, xyz, rgb)
    print(f"Saved {target} ({mode}; COLMAP support {support:.1%})", flush=True)
    return target
