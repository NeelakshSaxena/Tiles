"""Build or verify a dataset manifest.

Build:   venv\\Scripts\\python scripts\\make_manifest.py build NAME DATA_DIR --source URL --license SPDX
Verify:  venv\\Scripts\\python scripts\\make_manifest.py verify data\\manifests\\NAME.json DATA_DIR

`build` writes data/manifests/NAME.json with license_verified=false. A human sets it
to true only after reading the dataset's license (see CONTRIBUTING.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tiles.manifest import build_manifest, load_manifest, save_manifest, verify_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("name")
    b.add_argument("data_dir")
    b.add_argument("--source", required=True)
    b.add_argument("--license", required=True)
    b.add_argument("--version", default="1")
    b.add_argument("--notes", default="")
    b.add_argument("--out-dir", default="data/manifests")
    v = sub.add_parser("verify")
    v.add_argument("manifest")
    v.add_argument("data_dir")
    args = parser.parse_args()

    if args.cmd == "build":
        manifest = build_manifest(args.name, args.data_dir, args.source, args.license,
                                  version=args.version, notes=args.notes)
        out = Path(args.out_dir) / f"{args.name}.json"
        save_manifest(manifest, out)
        print(f"wrote {out}: {len(manifest['files'])} files, {manifest['total_bytes']} bytes")
        return 0

    problems = verify_manifest(load_manifest(args.manifest), args.data_dir)
    for p in problems:
        print(p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
