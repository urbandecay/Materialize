#!/usr/bin/env python3
"""Extract the imported BC1 cubemap faces and mips from GPL Materialize 1.78."""
# SPDX-License-Identifier: GPL-3.0-only

from argparse import ArgumentParser
from pathlib import Path
import struct

from extract_preview_meshes import Reader, serialized_objects


ENVIRONMENTS = {"Bridge", "Buildings", "Church", "Forest", "Room", "Shipyard", "Terrace"}


def pack_cube(body, resources):
    reader = Reader(body)
    name = reader.bytes(reader.read("I")).decode()
    if not name.startswith("CubeMap_") or name.removeprefix("CubeMap_") not in ENVIRONMENTS:
        return None
    reader.align()
    reader.skip(8)  # Texture base flags
    width, height, face_size, encoding, mips, _, faces, dimension = reader.read("8I")
    if width != 512 or height != width or encoding != 10 or mips != 10 or faces != 6 or dimension != 2:
        raise ValueError(f"Unexpected cubemap layout for {name}")

    # Texture settings, lightmap format, color space, and an empty inline pixel block.
    reader.skip(36)
    offset, length, path_length = reader.read("3I")
    path = reader.bytes(path_length)
    if path != b"sharedassets0.assets.resS" or length != faces * face_size or offset + length > len(resources):
        raise ValueError(f"Invalid streamed pixels for {name}")

    expected_size = sum(max(1, width >> (level + 2)) ** 2 * 8 for level in range(mips))
    if face_size != expected_size:
        raise ValueError(f"Inconsistent BC1 mip sizes for {name}")
    header = struct.pack("<4sII", b"MCB1", width, mips)
    return name.removeprefix("CubeMap_"), header + resources[offset:offset + length]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shared_assets", type=Path, help="Materialize_Data/sharedassets0.assets from 1.78")
    parser.add_argument("output", type=Path, nargs="?", default=Path("assets/environments"))
    args = parser.parse_args()
    resources = args.shared_assets.with_suffix(".assets.resS").read_bytes()
    cubes = {}
    for _, kind, body in serialized_objects(args.shared_assets.read_bytes()):
        if kind == 89:
            cube = pack_cube(body, resources)
            if cube:
                name, data = cube
                cubes[name] = data
    if cubes.keys() != ENVIRONMENTS:
        raise ValueError("The Windows player did not contain all seven environment cubemaps")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in cubes.items():
        (args.output / f"{name}.bc1").write_bytes(data)


if __name__ == "__main__":
    main()
