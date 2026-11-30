
#!/usr/bin/env python3
import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="/home/radiaw/orcd/scratch/da3/datasets/ASE/raw_train_150",
    )
    parser.add_argument("--output", default="results/ase_scene_index.json")
    args = parser.parse_args()

    root = Path(args.data_root)
    archives = sorted(root.glob("train_chunk_*.zip"))

    if not archives:
        raise RuntimeError(f"No ZIPs found in {root}")

    scenes = []

    for archive in archives:
        print(f"Scanning {archive.name}...", flush=True)

        with zipfile.ZipFile(archive) as zf:
            scene_files = {}

            for name in zf.namelist():
                if name.endswith("/"):
                    continue

                parts = name.split("/")
                if len(parts) < 2 or not parts[0].isdigit():
                    continue

                scene_id = int(parts[0])
                relpath = "/".join(parts[1:])
                entry = scene_files.setdefault(scene_id, [])
                entry.append(relpath)

            for scene_id, files in sorted(scene_files.items()):
                paths = set(files)

                def indexed_files(directory, suffix):
                    pattern = re.compile(
                        rf"{re.escape(directory)}/"
                        rf"{re.escape(suffix)}(\d+)\.png$"
                    )
                    return {
                        int(match.group(1))
                        for path in paths
                        if (match := pattern.match(path))
                    }

                rgb_ids = {
                    int(m.group(1))
                    for path in paths
                    if (m := re.match(r"rgb/vignette(\d+)\.jpg$", path))
                }
                depth_ids = indexed_files("depth", "depth")
                instance_ids = indexed_files("instances", "instance")

                scenes.append({
                    "scene_id": scene_id,
                    "archive": archive.name,
                    "num_files": len(files),
                    "num_rgb": len(rgb_ids),
                    "num_depth": len(depth_ids),
                    "num_instances": len(instance_ids),
                    "rgb_depth_intersection": len(rgb_ids & depth_ids),
                    "rgb_instance_intersection": len(rgb_ids & instance_ids),
                    "rgb_depth_exact_match": rgb_ids == depth_ids,
                    "rgb_instance_exact_match": rgb_ids == instance_ids,
                    "has_trajectory": "trajectory.csv" in paths,
                    "has_semidense_points": "semidense_points.csv.gz" in paths,
                    "has_semidense_observations": (
                        "semidense_observations.csv.gz" in paths
                    ),
                })

    scenes.sort(key=lambda x: x["scene_id"])

    scene_ids = [s["scene_id"] for s in scenes]
    if len(scene_ids) != len(set(scene_ids)):
        raise RuntimeError("Duplicate scene IDs found across archives")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scenes, indent=2))

    print(f"\nScenes indexed: {len(scenes)}")
    print(f"Scene ID range: {min(scene_ids)}–{max(scene_ids)}")
    print(f"RGB count distribution: {Counter(s['num_rgb'] for s in scenes)}")
    print(f"Depth count distribution: {Counter(s['num_depth'] for s in scenes)}")
    print(f"RGB/depth exact matches: "
          f"{sum(s['rgb_depth_exact_match'] for s in scenes)}/{len(scenes)}")
    print(f"RGB/instance exact matches: "
          f"{sum(s['rgb_instance_exact_match'] for s in scenes)}/{len(scenes)}")
    print(f"Saved: {output}")

if __name__ == "__main__":
    main()
