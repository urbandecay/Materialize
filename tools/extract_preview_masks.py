#!/usr/bin/env python3
"""Extract the imported BC1 lens masks and their mip levels from Materialize 1.78."""
# SPDX-License-Identifier: GPL-3.0-only

from argparse import ArgumentParser
from pathlib import Path
import struct

from extract_preview_meshes import Reader, serialized_objects


MASKS = {"LensDirt_01": "lens_dirt", "flareMask": "flare_mask", "vignette": "vignette"}


def pack_mask(body, resources):
    reader = Reader(body)
    name = reader.bytes(reader.read("I")).decode()
    if name not in MASKS:
        return None
    reader.align()
    reader.skip(8)  # Texture base flags
    width, height, byte_count, encoding, levels, _, images, dimension = reader.read("8I")
    if encoding != 10 or images != 1 or dimension != 2 or width < 1 or height < 1:
        raise ValueError(f"Unexpected BC1 texture layout for {name}")
    if levels != max(width, height).bit_length():
        raise ValueError(f"Incomplete mip chain for {name}")

    reader.skip(36)  # Texture settings, color space and inline pixel block size
    offset, length, path_length = reader.read("3I")
    path = reader.bytes(path_length)
    expected = sum(((max(1, width >> level) + 3) // 4) *
                   ((max(1, height >> level) + 3) // 4) * 8 for level in range(levels))
    if path != b"sharedassets0.assets.resS" or length != byte_count or length != expected:
        raise ValueError(f"Invalid streamed texture for {name}")
    if offset + length > len(resources):
        raise ValueError(f"Truncated streamed texture for {name}")
    header = struct.pack("<4sIII", b"MTB1", width, height, levels)
    return MASKS[name], header + resources[offset:offset + length]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shared_assets", type=Path, help="Materialize_Data/sharedassets0.assets from 1.78")
    parser.add_argument("output", type=Path, nargs="?", default=Path("assets/post"))
    args = parser.parse_args()
    resources = args.shared_assets.with_suffix(".assets.resS").read_bytes()
    masks = {}
    for _, kind, body in serialized_objects(args.shared_assets.read_bytes()):
        if kind == 28:
            mask = pack_mask(body, resources)
            if mask:
                name, data = mask
                masks[name] = data
    if set(masks) != set(MASKS.values()):
        raise ValueError("The Windows player did not contain all three post-processing masks")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in masks.items():
        (args.output / f"{name}.bc1").write_bytes(data)


if __name__ == "__main__":
    main()
