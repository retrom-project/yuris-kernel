#!/usr/bin/env python3
"""Build the fixed YU-RIS Web ABI candidate and deterministic corresponding source archive."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_COMMIT = "a85815a42757630ce188fdad368c2dfc444d4773"
FONT_SHA = "a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da"
FONT_LICENSE_SHA = "1c05c68c34f9708415aada51f17e1b0092d2cea709bf4a94cd38114f9e73d7d9"


def run(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def git(*args) -> str:
    if not (ROOT / ".git").exists():
        identity = json.loads((ROOT / ".retrom-source.json").read_text(encoding="utf-8"))
        dirty = identity["dirty"] or source_rows() != identity["rows"]
        return {
            ("branch", "--show-current"): identity["branch"],
            ("rev-parse", "HEAD"): identity["commit"],
            ("status", "--porcelain"): "modified source snapshot" if dirty else "",
        }[args]
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sources() -> list[str]:
    if not (ROOT / ".git").exists():
        return json.loads((ROOT / ".retrom-source.json").read_text(encoding="utf-8"))["files"]
    raw = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted(set(raw.split("\0")) - {""})


def source_rows() -> list[dict]:
    rows = {} if (ROOT / ".git").exists() else {
        r["path"]: r for r in json.loads((ROOT / ".retrom-source.json").read_text(encoding="utf-8"))["rows"]
    }
    for name in sources():
        path = ROOT / name
        if path.is_file():
            rows[name] = {
                "path": name,
                "mode": "100755" if path.stat().st_mode & 0o111 else "100644",
                "sha256": digest(path),
            }
        else:
            rows.pop(name, None)
    return [rows[name] for name in sorted(rows)]


def tree_digest() -> str:
    payload = json.dumps(source_rows(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def find_existing_font(filename: str, expected_sha: str) -> Path | None:
    # Reuse locally cached verified font inputs if already present in sibling core checkouts.
    for parent in ROOT.parents:
        for rel in (
            "project/retrom-core/ethornell-rs/dist/retrom-inputs/font",
            "project/retrom-core/siglus_rs/dist/retrom-inputs/font",
        ):
            cand = parent / rel / filename
            if cand.is_file() and digest(cand) == expected_sha:
                return cand
    return None


def fetch_verified(url: str, path: Path, expected: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        existing = find_existing_font(path.name, expected)
        if existing is not None:
            shutil.copyfile(existing, path)
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
    if digest(path) != expected:
        raise ValueError("YURIS_BUILD_INPUT_HASH_MISMATCH:" + path.name)


def resolve_wasm_bindgen() -> str:
    env_bin = os.environ.get("WASM_BINDGEN")
    if env_bin:
        return env_bin
    in_path = shutil.which("wasm-bindgen")
    if in_path:
        return in_path
    for parent in ROOT.parents:
        cand = parent / "tools/wasm-bindgen/0.2.130-linux-x64/wasm-bindgen-0.2.130-x86_64-unknown-linux-musl/wasm-bindgen"
        if cand.is_file():
            return str(cand)
    return "wasm-bindgen"


def build_input(name: str) -> bool:
    if name.startswith(("platform/retrom/node_modules/", "build/", "dist/", "target/")):
        return False
    return (
        name.startswith((
            "crates/",
            "third_party/",
            "platform/retrom/",
            "tools/",
            ".github/rpg-runtime/",
        ))
        or name in {
            "Cargo.toml",
            "Cargo.lock",
            "LICENSE",
            "NOTICE",
            "THIRD-PARTY-NOTICES.md",
            "retrom-fork.json",
            "RETROM.md",
        }
    )


def write_source_archive(output: Path):
    files = [name for name in sources() if build_input(name) and (ROOT / name).is_file()]
    rows = source_rows()
    identity = {
        "files": files,
        "rows": rows,
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }
    entries: dict[str, tuple[Path | None, bytes | None]] = {
        name: (ROOT / name, None) for name in files
    }
    entries[".retrom-source.json"] = (
        None,
        (json.dumps(identity, sort_keys=True, indent=2) + "\n").encode(),
    )
    with output.open("wb") as raw_file, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw_file, mtime=0
    ) as gz, tarfile.open(fileobj=gz, mode="w|") as tar:
        for name, (path, content) in sorted(entries.items()):
            payload = content if content is not None else path.read_bytes()
            info = tarfile.TarInfo("yuris-kernel/" + name)
            info.size = len(payload)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o755 if path and (path.stat().st_mode & 0o111) else 0o644
            tar.addfile(info, io.BytesIO(payload))


def main():
    output = Path(sys.argv[1])
    if not output.is_absolute() or output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise ValueError("YURIS_EMPTY_ABSOLUTE_OUTPUT_REQUIRED")
    output.mkdir(parents=True, exist_ok=True)

    run("npm", "ci", "--prefix", "platform/retrom")
    run("npm", "test", "--prefix", "platform/retrom")

    source = tree_digest()
    font_root = ROOT / "dist/retrom-inputs/font"
    font = font_root / "NotoSansSC.ttf"
    font_license = font_root / "OFL.txt"
    fetch_verified(
        f"https://raw.githubusercontent.com/google/fonts/{FONT_COMMIT}/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf",
        font,
        FONT_SHA,
    )
    fetch_verified(
        f"https://raw.githubusercontent.com/google/fonts/{FONT_COMMIT}/ofl/notosanssc/OFL.txt",
        font_license,
        FONT_LICENSE_SHA,
    )

    cargo_home = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo"))).resolve()
    env = dict(
        os.environ,
        RUSTFLAGS=f"-C target-feature=+simd128 --remap-path-prefix={ROOT}=. --remap-path-prefix={cargo_home}=/cargo",
    )
    profile = os.environ.get("YURIS_CARGO_PROFILE", "release")
    cargo_args = ["cargo", "build", "--locked", "--target", "wasm32-unknown-unknown", "-p", "yu-host-retrom"]
    if profile == "release":
        cargo_args.append("--release")
        wasm_path = ROOT / "target/wasm32-unknown-unknown/release/yu_host_retrom.wasm"
    else:
        cargo_args.extend(["--profile", profile])
        wasm_path = ROOT / f"target/wasm32-unknown-unknown/{profile}/yu_host_retrom.wasm"
    cargo_args.extend(["-j", os.environ.get("YURIS_BUILD_JOBS", "6")])
    run(*cargo_args, env=env)

    bindgen = resolve_wasm_bindgen()
    ver = subprocess.check_output([bindgen, "--version"]).decode().strip()
    if ver != "wasm-bindgen 0.2.130":
        raise ValueError(f"YURIS_WASM_BINDGEN_VERSION_MISMATCH: {ver}")
    pkg_dir = ROOT / "build/retrom/pkg"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    run(bindgen, str(wasm_path), "--target", "web", "--out-dir", str(pkg_dir))

    esbuild = str(ROOT / "platform/retrom/node_modules/.bin/esbuild")
    banner = "/*! yuris-kernel: GPL-3.0-or-later; see LICENSE, THIRD-PARTY-NOTICES.md and yuris-source.tar.gz. */"
    for entry, out_name in [("bridge.mjs", "yuris.mjs"), ("worker.mjs", "yuris-worker.mjs")]:
        run(
            esbuild,
            "platform/retrom/" + entry,
            "--bundle",
            "--format=esm",
            "--target=es2022",
            "--legal-comments=inline",
            "--minify",
            f"--banner:js={banner}",
            f"--outfile={output / out_name}",
        )

    shutil.copyfile(ROOT / "platform/retrom/audio-worklet.mjs", output / "audio-worklet.mjs")
    shutil.copyfile(pkg_dir / "yu_host_retrom_bg.wasm", output / "yuris_bg.wasm")
    shutil.copyfile(font, output / "font.ttf")
    shutil.copyfile(font_license, output / "FONT-OFL.txt")
    shutil.copyfile(ROOT / "LICENSE", output / "LICENSE")
    shutil.copyfile(ROOT / "THIRD-PARTY-NOTICES.md", output / "THIRD-PARTY-NOTICES.md")
    write_source_archive(output / "yuris-source.tar.gz")

    if tree_digest() != source:
        raise ValueError("YURIS_SOURCE_CHANGED_DURING_BUILD")

    descriptor = {
        "schemaVersion": 1,
        "kind": "RETROM_CORE_CANDIDATE_V1",
        "coreId": "yuris",
        "repository": "https://github.com/retrom-project/yuris-kernel",
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "sourceTreeSha256": source,
        "adapterAbi": "yuris-host-v1",
        "files": [
            {"filename": p.name, "sizeBytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(output.iterdir())
        ],
    }
    (output / "retrom-core-candidate.json").write_text(
        json.dumps(descriptor, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
