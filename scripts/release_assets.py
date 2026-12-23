"""Stage release assets or download and verify the published checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "release_assets.json"
CHUNK_SIZE = 8 * 1024 * 1024


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = [item["asset_name"] for item in manifest["assets"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate release asset names")
    for item in manifest["assets"]:
        path = ROOT / item["path"]
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"Asset path escapes repository: {item['path']}")
    return manifest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage(manifest: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checksums = []
    for item in manifest["assets"]:
        if item.get("release_tag", manifest["tag"]) != manifest["tag"]:
            continue
        source = ROOT / item["path"]
        if not source.is_file() or source.stat().st_size != item["size_bytes"]:
            raise FileNotFoundError(f"Missing or wrong-sized release source: {source}")
        destination = output_dir / item["asset_name"]
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise ValueError(f"Existing link points to a different file: {destination}")
        elif destination.exists():
            raise FileExistsError(destination)
        else:
            destination.symlink_to(source.resolve())
        checksums.append(f"{item['sha256']}  {item['asset_name']}")
        print(destination)
    (output_dir / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print(output_dir / "SHA256SUMS")


def download(manifest: dict, stage_filter: str | None, skip_weights: bool) -> None:
    repository = manifest["repository"]
    tag = manifest["tag"]
    for item in manifest["assets"]:
        relative = Path(item["path"])
        if stage_filter and relative.parts[:2] == ("result", stage_filter):
            pass
        elif stage_filter and relative.parts[0] == "result":
            continue
        if skip_weights and relative.parts[0] == "weights":
            continue
        destination = ROOT / relative
        if destination.exists():
            if destination.stat().st_size == item["size_bytes"] and sha256(destination) == item["sha256"]:
                print(f"Verified existing {destination}")
                continue
            raise ValueError(f"Existing file has a different checksum: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".download")
        if temporary.exists():
            raise FileExistsError(f"Remove the incomplete download before retrying: {temporary}")
        item_tag = item.get("release_tag", tag)
        url = f"https://github.com/{repository}/releases/download/{quote(item_tag)}/{quote(item['asset_name'])}"
        request = Request(url, headers={"User-Agent": "MMSTM-release-downloader"})
        digest = hashlib.sha256()
        size = 0
        try:
            with urlopen(request, timeout=120) as response, temporary.open("xb") as output:
                while chunk := response.read(CHUNK_SIZE):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Downloaded asset failed checksum verification: {item['asset_name']}")
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        print(f"Downloaded {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Release asset manifest (default: release_assets.json)")
    subcommands = parser.add_subparsers(dest="command", required=True)
    stage_parser = subcommands.add_parser("stage", help="Create release asset links without copying large files")
    stage_parser.add_argument("--output-dir", type=Path, default=Path("/tmp/mmstm-release-assets"))
    download_parser = subcommands.add_parser("download", help="Download release assets into their expected paths")
    download_parser.add_argument("--stage", choices=["dual_encoder", "dual_encoder_rgb_heavy", "dual_encoder_pose_heavy"])
    download_parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.command == "stage":
        stage(manifest, args.output_dir)
    else:
        download(manifest, args.stage, args.skip_weights)


if __name__ == "__main__":
    main()
