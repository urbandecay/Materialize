#!/usr/bin/env python3
"""Pack the GPL Materialize 1.78 preview meshes as indexed, little-endian triangles."""
# SPDX-License-Identifier: GPL-3.0-only

from argparse import ArgumentParser
from pathlib import Path
import struct


class Reader:
    def __init__(self, data, offset=0):
        self.data = data
        self.offset = offset

    def read(self, fmt):
        values = struct.unpack_from("<" + fmt, self.data, self.offset)
        self.offset += struct.calcsize("<" + fmt)
        return values[0] if len(values) == 1 else values

    def skip(self, length):
        self.offset += length

    def align(self):
        self.offset = (self.offset + 3) & ~3

    def bytes(self, length):
        end = self.offset + length
        if end > len(self.data):
            raise ValueError("Truncated Unity asset")
        result = self.data[self.offset:end]
        self.offset = end
        return result


def serialized_objects(data):
    _, size, version, base = struct.unpack_from(">4I", data)
    if version != 17 or size != len(data) or data[16] != 0:
        raise ValueError("Expected a Unity 2017 little-endian serialized asset")
    metadata = Reader(data, data.index(0, 20) + 1)
    _, type_tree, count = metadata.read("i?i")
    if type_tree:
        raise ValueError("Expected the Windows player's compiled assets")
    types = []
    for _ in range(count):
        class_id, _, _ = metadata.read("i?h")
        metadata.skip(16 + (16 if class_id == 114 else 0))
        types.append(class_id)
    for _ in range(metadata.read("i")):
        metadata.align()
        path_id, offset, length, type_index = metadata.read("qIIi")
        yield path_id, types[type_index], data[base + offset:base + offset + length]


def pack_mesh(body, expected_name):
    reader = Reader(body)
    name = reader.bytes(reader.read("I")).decode()
    reader.align()
    if name != expected_name or reader.read("I") != 1:
        raise ValueError(f"Unexpected submeshes for {name}")
    first, count, topology, base, start, vertices = reader.read("6I")
    reader.skip(24)  # Local bounds
    if first or topology or base or start or any(reader.read("7I")):
        raise ValueError(f"Expected an unskinned triangle mesh for {name}")
    compression, *_ = reader.read("4B")
    index_format = reader.read("I")
    index_bytes = reader.bytes(reader.read("I"))
    reader.align()
    if compression or index_format or len(index_bytes) != count * 2 or reader.read("I"):
        raise ValueError(f"Unexpected index data for {name}")
    _, number, channel_count = reader.read("3I")
    channels = [reader.read("4B") for _ in range(channel_count)]
    vertex_bytes = reader.bytes(reader.read("I"))
    if number != vertices or not vertices or len(vertex_bytes) % vertices:
        raise ValueError(f"Unexpected vertex data for {name}")
    stride = len(vertex_bytes) // vertices

    # Position, normal, tangent (including handedness), and the first UV layer.
    attributes = ((0, 3), (1, 3), (7, 4), (3, 2))
    out = bytearray(struct.pack("<4sII", b"MTG1", vertices, count))
    for i in range(vertices):
        for slot, components in attributes:
            stream, offset, encoding, dimension = channels[slot]
            if stream or encoding or dimension != components or offset + components * 4 > stride:
                raise ValueError(f"Unexpected attribute format for {name}")
            start = stride * i + offset
            out.extend(vertex_bytes[start:start + components * 4])
    out.extend(index_bytes)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shared_assets", type=Path, help="Materialize_Data/sharedassets0.assets from 1.78")
    parser.add_argument("output", type=Path, nargs="?", default=Path("assets/meshes"))
    args = parser.parse_args()
    names = {
        50: ("cylinder", "cylinder"),
        51: ("Sphere001", "sphere"),
        52: ("box", "cube"),
        53: ("box", "frame"),
        54: ("plane", "plane"),
    }
    meshes = {key: body for key, kind, body in serialized_objects(args.shared_assets.read_bytes()) if kind == 43}
    packed = {target: pack_mesh(meshes[key], source) for key, (source, target) in names.items()}
    defaults = args.shared_assets.parent / "Resources" / "unity default resources"
    if defaults.is_file():
        sphere = next((body for key, kind, body in serialized_objects(defaults.read_bytes())
                       if key == 10207 and kind == 43), None)
        if sphere is None:
            raise ValueError(f"Could not find the Materialize 1.78 scene sphere in {defaults}")
        packed["scene-sphere"] = pack_mesh(sphere, "Sphere")
    args.output.mkdir(parents=True, exist_ok=True)
    for target, content in packed.items():
        (args.output / f"{target}.mesh").write_bytes(content)


if __name__ == "__main__":
    main()
