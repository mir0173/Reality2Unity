"""Reconstruct a photo folder and optionally export its Unity game map."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Folder of overlapping photos")
    parser.add_argument("output", type=Path, help="Dedicated output folder for this photo set")
    parser.add_argument("--size", type=int, default=1200, help="Longest undistorted image edge")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Save camera poses and undistorted photos, then stop. Runs on CPU.")
    parser.add_argument("--acmmp", type=Path, help="Path to an already built ACMMP executable")
    parser.add_argument("--converter", type=Path, help="Path to the ACMMP colmap2mvsnet_acm.py script")
    parser.add_argument("--colmap", type=Path, help="CUDA-enabled COLMAP executable when PyCOLMAP is CPU-only")
    parser.add_argument("--method", choices=("colmap", "hybrid"), default="colmap",
                        help="Use COLMAP alone or combine COLMAP and DA3")
    parser.add_argument("--unity-project", type=Path, help="Export a map into this Unity project")
    parser.add_argument("--unity-editor", type=Path, help="Optional Unity executable to save the scene")
    parser.add_argument("--name", help="Map name, defaults to the photo folder name")
    args = parser.parse_args(argv)
    if (args.acmmp is None) != (args.converter is None):
        parser.error("--acmmp and --converter must be supplied together")
    if args.size <= 0:
        parser.error("--size must be positive")
    if args.method == "hybrid" and args.acmmp:
        parser.error("--method hybrid uses COLMAP and DA3. Omit --acmmp.")
    if (args.unity_editor or args.name) and not args.unity_project:
        parser.error("--unity-editor and --name require --unity-project")
    if args.prepare_only and args.unity_project:
        parser.error("Use --prepare-only or --unity-project for each run.")
    return args


def image_manifest(images, photos, size):
    manifest = {}
    for photo in photos:
        with photo.open("rb") as stream:
            manifest[photo.relative_to(images).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"image_size": size, "photos": manifest}


def require_matching_input(output, manifest):
    path = output / "input.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Input photos or image size have changed. Choose another output folder.")
        return
    with path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)


def prepare(cm, images, output, image_names, size):
    sparse = output / "sparse"
    if not sparse.is_dir():
        with TemporaryDirectory(prefix="sfm-", dir=output) as directory:
            work = Path(directory)
            db = work / "database.db"
            print("1/3  Extracting features and matching photos", flush=True)
            cm.extract_features(db, images, image_names=image_names, device=cm.Device.cpu)
            cm.match_exhaustive(db, device=cm.Device.cpu)
            print("1/3  Estimating camera positions", flush=True)
            models = cm.incremental_mapping(db, images, work / "models")
            if not models:
                raise RuntimeError("No camera model was reconstructed. Check overlap between photos.")
            model = max(models.values(), key=lambda rec: (rec.num_reg_images(), rec.num_points3D()))
            checkpoint = work / "sparse"
            checkpoint.mkdir()
            model.write(checkpoint)
            checkpoint.rename(sparse)
    else:
        model = cm.Reconstruction(sparse)
        print("1/3  Reusing saved camera positions", flush=True)

    registered = model.num_reg_images()
    print(f"Registered {registered}/{len(image_names)} photos in the largest connected model", flush=True)
    dense = output / "dense"
    if dense.is_dir():
        print("2/3  Reusing undistorted photos", flush=True)
        return dense
    print("2/3  Undistorting registered photos", flush=True)
    with TemporaryDirectory(prefix="undistort-", dir=output) as directory:
        stage = Path(directory) / "dense"
        stage.mkdir()
        cm.undistort_images(stage, sparse, images,
                            undistort_options=cm.UndistortCameraOptions(max_image_size=size))
        stage.rename(dense)
    return dense


def colmap_cloud(cm, output, dense, size, target, executable=None):
    completed = output / "patchmatch.done"
    if not completed.is_file():
        print("3/3  Estimating multi-view depth with COLMAP", flush=True)
        if executable:
            subprocess.run([str(executable.resolve()), "patch_match_stereo", "--workspace_path", str(dense),
                            "--PatchMatchStereo.max_image_size", str(size),
                            "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.cache_size", "2.0"],
                           check=True)
        elif cm.has_cuda:
            pm = cm.PatchMatchOptions(max_image_size=size, geom_consistency=True, cache_size=2.0)
            cm.patch_match_stereo(dense, options=pm)
        else:
            raise RuntimeError("Provide --colmap with a CUDA-enabled executable, use CUDA PyCOLMAP, "
                               "or use --prepare-only.")
        completed.touch()
    print("3/3  Fusing depth maps", flush=True)
    with TemporaryDirectory(prefix="fusion-", dir=output) as directory:
        partial = Path(directory) / target.name
        fusion = cm.StereoFusionOptions(max_image_size=size, min_num_pixels=3,
                                        use_cache=True, cache_size=2.0)
        cm.stereo_fusion(partial, dense, input_type="geometric", options=fusion, output_type="ply")
        validate_cloud(partial)
        partial.replace(target)


def validate_cloud(path):
    with path.open("rb") as file:
        for line in file:
            if line.startswith(b"element vertex ") and int(line.split()[-1]) > 0:
                return
            if line.strip() == b"end_header":
                break
    raise RuntimeError(f"No vertices in {path}")


def acmmp_cloud(output, dense, executable, converter, target):
    print("3/3  Preparing ACMMP camera and image inputs", flush=True)
    with TemporaryDirectory(prefix="acmmp-", dir=output) as directory:
        work = Path(directory)
        script = work / converter.name
        # Upstream uses a NumPy function removed from current versions.
        source = converter.read_text(encoding="utf-8").replace("np.asscalar(transformed[2])",
                                                              "transformed[2].item()")
        source = source.replace("id_intersect = [it for it in id_i if it in id_j]",
                                "id_intersect = np.intersect1d(id_i, id_j)")
        script.write_text(source, encoding="utf-8")
        scene = work / "scene"
        subprocess.run([sys.executable, "-u", str(script), "--dense_folder", str(dense),
                        "--save_folder", str(scene), "--model_ext", ".bin"], check=True)
        print("3/3  Reconstructing the point cloud with ACMMP", flush=True)
        subprocess.run([str(executable.resolve()), str(scene)], check=True)
        cloud = scene / "ACMMP/ACMMP_model.ply"
        validate_cloud(cloud)
        cloud.replace(target)


def main(argv=None):
    args = arguments(argv)
    import pycolmap as cm

    images, output = args.images.resolve(), args.output.resolve()
    if args.unity_project:
        from terrain_generation.unity_map import map_destination

        project, name = map_destination(args.unity_project, args.name or images.name)
    if output == images or images in output.parents:
        raise RuntimeError("Choose an output folder outside the input folder.")
    photos = sorted(p for p in images.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(photos) < 2:
        raise RuntimeError("Expected at least two overlapping photos.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = image_manifest(images, photos, args.size)
    require_matching_input(output, manifest)
    dense = prepare(cm, images, output, list(manifest["photos"]), args.size)
    if args.prepare_only:
        print(f"Saved camera model and undistorted photos at {output}")
        return
    target = output / ("acmmp.ply" if args.acmmp else "colmap.ply")
    if not target.is_file():
        if args.acmmp:
            acmmp_cloud(output, dense, args.acmmp, args.converter, target)
        else:
            colmap_cloud(cm, output, dense, args.size, target, executable=args.colmap)
    if args.method == "hybrid":
        from .da3_backend import hybrid_cloud

        target = hybrid_cloud(output, target)
    print(f"Saved {target}")
    if args.unity_project:
        from terrain_generation.unity_map import create_map

        create_map(target, dense / "sparse", project, name, args.unity_editor)
