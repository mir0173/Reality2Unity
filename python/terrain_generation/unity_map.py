"""Generate a Unity Terrain and detail mesh from a registered point cloud."""

import argparse
from pathlib import Path
import subprocess


def map_destination(project, name):
    project = project.resolve()
    if not (project / "ProjectSettings" / "ProjectVersion.txt").is_file():
        raise ValueError(f"Not a Unity project folder: {project}")
    if not name.strip() or name in (".", "..") or any(char in name for char in '/\\:*?"<>|'):
        raise ValueError("Map name must be a valid single folder name.")
    return project, name


def create_map(cloud, cameras, project, name, unity_editor=None):
    from .map_export import export

    target = project / "Assets" / "MapInputs" / name
    export(cameras, cloud, target)
    print(f"Saved Unity map inputs to {target}", flush=True)
    if unity_editor:
        subprocess.run([str(unity_editor.resolve()), "-batchmode", "-nographics", "-quit",
                        "-projectPath", str(project), "-executeMethod", "PhotoMapScene.BuildSelected",
                        "-mapName", name, "-logFile", str(project / "reality2unity.log")], check=True)
        scene = project / "Assets" / "Generated" / name / f"{name}.unity"
        if not scene.is_file():
            raise RuntimeError(f"Unity did not create the expected scene: {scene}")
        print(f"Saved Unity scene to {scene}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path)
    parser.add_argument("cameras", type=Path, help="COLMAP model in the same frame as the cloud")
    parser.add_argument("--unity-project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--unity-editor", type=Path)
    args = parser.parse_args(argv)
    project, name = map_destination(args.unity_project, args.name)
    create_map(args.cloud, args.cameras, project, name, args.unity_editor)
