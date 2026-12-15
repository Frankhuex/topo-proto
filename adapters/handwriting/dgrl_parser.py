"""Parser for official CASIA-HWDB 2.x `.dgrl` binary text-line files.

Extracts real Chinese handwritten text-line images along with their ground-truth
writer IDs (parsed from filenames such as `001-P16.dgrl` -> writer `001`) and
saves height-normalized PNGs plus a JSONL manifest for fast DataLoader I/O.
"""

from __future__ import annotations

import argparse
import json
import struct
import zipfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def parse_writer_id(dgrl_name: str) -> str:
    """Extract writer ID from a CASIA-HWDB2 filename like `001-P16.dgrl`."""
    stem = Path(dgrl_name).stem
    if "-" in stem:
        return stem.split("-", 1)[0]
    return stem.split("_", 1)[0]


def iter_dgrl_lines(raw_bytes: bytes) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(line_idx, grayscale_uint8_image)` pairs from a `.dgrl` byte buffer."""
    offset = 0
    if len(raw_bytes) < 40:
        return

    header_size = struct.unpack_from("<I", raw_bytes, offset)[0]
    offset += 4
    # format_code (8B) + illustration (header_size - 36) + code_type (20B)
    # code_length (2B) + bits_per_pixel (2B) sit at the end of header_size
    code_length = struct.unpack_from("<H", raw_bytes, header_size - 4)[0]
    bits_per_pixel = struct.unpack_from("<H", raw_bytes, header_size - 2)[0]
    if bits_per_pixel != 8:
        return

    offset = header_size
    # Page image height, width, line_num
    _img_h, _img_w, line_num = struct.unpack_from("<III", raw_bytes, offset)
    offset += 12

    for line_idx in range(line_num):
        if offset + 4 > len(raw_bytes):
            break
        char_num = struct.unpack_from("<I", raw_bytes, offset)[0]
        offset += 4
        # Skip character labels
        offset += char_num * code_length
        if offset + 16 > len(raw_bytes):
            break
        _top, _left, height, width = struct.unpack_from("<IIII", raw_bytes, offset)
        offset += 16
        num_pixels = height * width
        if offset + num_pixels > len(raw_bytes):
            break
        if height >= 8 and width >= 16:
            bitmap = np.frombuffer(
                raw_bytes, dtype=np.uint8, count=num_pixels, offset=offset
            ).reshape(height, width)
            yield line_idx, bitmap
        offset += num_pixels


def extract_zip_split(
    zip_path: Path,
    out_dir: Path,
    target_height: int = 64,
    min_width: int = 96,
) -> dict[str, int]:
    """Extract all `.dgrl` lines from a CASIA-HWDB2 zip into PNGs + manifest.jsonl."""
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    num_lines = 0
    writers: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf, manifest_path.open(
        "w", encoding="utf-8"
    ) as mf:
        dgrl_members = sorted(
            m for m in zf.namelist() if m.lower().endswith(".dgrl") and not m.startswith("__MACOSX")
        )
        for member in dgrl_members:
            writer_id = parse_writer_id(member)
            page_stem = Path(member).stem
            raw_bytes = zf.read(member)

            w_dir = img_root / writer_id
            w_dir.mkdir(parents=True, exist_ok=True)

            for line_idx, gray in iter_dgrl_lines(raw_bytes):
                h, w = gray.shape[:2]
                new_w = max(16, int(round(target_height * (w / float(h)))))
                if new_w < min_width:
                    continue
                resized = cv2.resize(
                    gray, (new_w, target_height), interpolation=cv2.INTER_AREA
                )
                rel_path = f"images/{writer_id}/{page_stem}_L{line_idx:02d}.png"
                cv2.imwrite(str(out_dir / rel_path), resized)
                mf.write(
                    json.dumps(
                        {
                            "path": rel_path,
                            "writer_id": writer_id,
                            "width": new_w,
                            "height": target_height,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                num_lines += 1
                writers.add(writer_id)

    stats = {"num_writers": len(writers), "num_lines": num_lines}
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CASIA-HWDB 2.x .dgrl zips.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/casia_hwdb/raw"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/casia_hwdb/processed"),
    )
    parser.add_argument("--target-height", type=int, default=64)
    args = parser.parse_args()

    for split_name, zip_name in [
        ("train", "HWDB2.0Train.zip"),
        ("test", "HWDB2.0Test.zip"),
    ]:
        zp = args.raw_dir / zip_name
        if not zp.exists():
            print(f"[Skip] {zp} not found")
            continue
        split_out = args.out_dir / split_name
        if (split_out / "manifest.jsonl").exists() and (split_out / "stats.json").exists():
            stats = json.loads((split_out / "stats.json").read_text(encoding="utf-8"))
            print(f"[Cached] {split_name}: {stats}")
            continue
        print(f"[Extract] {zp} -> {split_out} ...")
        stats = extract_zip_split(zp, split_out, target_height=args.target_height)
        print(f"[Done] {split_name}: {stats}")


if __name__ == "__main__":
    main()
