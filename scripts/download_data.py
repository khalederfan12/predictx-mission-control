"""Download NASA C-MAPSS turbofan degradation dataset (FD001-FD004).

Primary official source: NASA Prognostics Data Repository (CMAPSSData.zip).
Fallback reputable GitHub mirror if the NASA endpoint is unreachable.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

SOURCES = [
    (
        "NASA Prognostics Data Repository (official mirror via GitHub raw / NASA)",
        "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    ),
    (
        "NASA PCoE CMAPSS (direct S3 / legacy)",
        "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
    ),
    (
        "GitHub mirror (hankroark/Turbofan-Engine-Degradation)",
        "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/{filename}",
    ),
]

SUBSET_FILES = {
    "FD001": ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"],
    "FD002": ["train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt"],
    "FD003": ["train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"],
    "FD004": ["train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; predictive-maintenance-mlops/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _extract_from_zip(raw_zip: bytes, output_dir: Path, needed: set[str]) -> list[str]:
    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = zf.namelist()
        # Handle nested zip if present (e.g. NASA S3 archive contains CMAPSSData.zip)
        inner_zips = [n for n in names if n.lower().endswith("cmapssdata.zip")]
        if inner_zips and not any(Path(n).name in needed for n in names):
            nested = zf.read(inner_zips[0])
            return _extract_from_zip(nested, output_dir, needed)
        for member in names:
            base = Path(member).name
            if base in needed:
                target = output_dir / base
                target.write_bytes(zf.read(member))
                extracted.append(base)
    return extracted


def download_cmapss(output_dir: Path, subsets: list[str]) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)
    needed: set[str] = set()
    for s in subsets:
        needed.update(SUBSET_FILES[s])

    existing = {f for f in needed if (output_dir / f).exists() and (output_dir / f).stat().st_size > 0}
    if existing == needed:
        print(f"All requested files already exist in {output_dir}: {sorted(existing)}")
        for fname in sorted(existing):
            p = output_dir / fname
            print(f"  {fname}: {p.stat().st_size:,} bytes | sha256={sha256_file(p)[:16]}...")
        return True

    for label, url in SOURCES:
        print(f"Trying source: {label}")
        try:
            if "{filename}" in url:
                got = []
                for fname in sorted(needed):
                    data = _download_bytes(url.format(filename=fname))
                    if len(data) < 100:
                        raise ValueError(f"Unexpected small response for {fname}")
                    (output_dir / fname).write_bytes(data)
                    got.append(fname)
                if set(got) == needed:
                    print(f"SUCCESS via {label}")
                    for fname in sorted(needed):
                        p = output_dir / fname
                        print(f"  {fname}: {p.stat().st_size:,} bytes | sha256={sha256_file(p)[:16]}...")
                    return True
            else:
                raw_zip = _download_bytes(url, timeout=90)
                extracted = _extract_from_zip(raw_zip, output_dir, needed)
                if set(extracted) >= needed:
                    print(f"SUCCESS via {label}")
                    for fname in sorted(needed):
                        p = output_dir / fname
                        print(f"  {fname}: {p.stat().st_size:,} bytes | sha256={sha256_file(p)[:16]}...")
                    return True
                print(f"  Archive downloaded but missing files: {sorted(needed - set(extracted))}")
        except Exception as exc:
            print(f"  Failed ({type(exc).__name__}): {exc}")

    print("\nCould not download NASA C-MAPSS automatically.")
    print("Manual instructions:")
    print("  1. Download CMAPSSData.zip from NASA Prognostics Data Repository:")
    print("     https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/")
    print("     (or Kaggle: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)")
    print(f"  2. Extract train_FD001.txt, test_FD001.txt, RUL_FD001.txt into: {output_dir.resolve()}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download NASA C-MAPSS dataset files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--subsets", nargs="+", default=["FD001"], choices=sorted(SUBSET_FILES.keys()))
    args = parser.parse_args()
    ok = download_cmapss(args.output_dir, args.subsets)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
