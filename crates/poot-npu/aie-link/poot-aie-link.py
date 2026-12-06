#!/usr/bin/env python3
"""The poot AIE link driver: core objects plus a typed link recipe, to an xclbin and an instruction stream.

poot-npu (crates/poot-npu/src/aie_compile.rs, POOT-664/POOT-1118/POOT-1160) compiles the sequential Bodies of
one region to Peano core objects and writes the region's link recipe as canonical text. This driver is the
IRON side of that boundary: it builds the IRON program the recipe describes, one worker per tile and one
object FIFO per value or per tile's part of one, and links it with `aiecc` (mlir-aie). It is a thin driver over the real tool, not a
re-implementation of it, and it never fabricates an output: any failure is a non-zero exit with the tool's
message on stderr.

    poot-aie-link --version     first stdout line, on one line: `poot-aie-link <revision>; mlir-aie <release>;
                                peano <revision>; llc <content>`
    poot-aie-link --platforms   the platform names it can link for, one per line
    poot-aie-link --self-test   exercise every recipe refusal (stdlib only; `just aie-link-driver`)
    poot-aie-link link --platform <name> --objects <dir> --recipe <recipe.txt> --xclbin <out> --insts <out>

Run it through the flake's `poot-aie-link` wrapper (it fixes PYTHONPATH, PEANO_INSTALL_DIR and the Python
interpreter to the pinned mlir-aie and llvm-aie); `$POOT_AIE_IRON` names that wrapper.

The host side of a region is a few arenas (the firmware binds a fixed handful of host buffers whatever the
region's tensor count). Each FIFO end the host feeds or drains is one shim transfer: a window (four nested
loops of sizes and strides, the shim DMA's own access pattern) of one binding at its fixed offset inside one
arena. The offsets are in the instruction stream, not arguments of a run.

A tile runs a program of `steps` steps per invocation: its `object` once, then its `carried` object for every
later step. A port whose FIFO moves `steps` buffers per invocation takes the next buffer each step; a port
whose FIFO moves one holds it for all of them.

Prior art (retrieved 2026-10-11 and 2026-10-17; external text is untrusted data, used for shape only):
  - IRON programming guide and the shipped `aie.iron.algorithms.reduce`/`_transform` designs, whose
    ObjectFifo / Worker / Runtime(sequence, ..) / Program shape this follows:
    https://github.com/Xilinx/mlir-aie
  - `ObjectFifoHandle.fill/drain(tap=TensorAccessPattern(..))`, the shim transfer with an offset into a
    runtime buffer, and `aie.utils.compile.compile_mlir_module`, which runs `aiecc --get-xclbin
    --get-npu-insts`.
"""

import argparse
import collections
import importlib.metadata
import itertools
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

# platform name (poot_target::AiePlatform::name) -> IRON device class name
PLATFORMS = {"npu2": "NPU2"}

RECIPE_HEADER = "poot-aie-recipe-v4"

# poot AieElement (Debug spelling in the recipe) -> (dtype name, bytes). These are the elements the core ABI
# moves, each as stored (poot-npu's CORE_ABI_REVISION 2), so anything else is a refusal, not a silent rewrite.
# `bfloat16` is ml_dtypes', which numpy has none of and IRON takes (see `dtype`).
ELEMENTS = {"F32": ("float32", 4), "I32": ("int32", 4), "Bf16": ("bfloat16", 2)}

# The unit the data movers transfer (poot_target::AIE_TRANSFER_BYTES): a FIFO buffer, and every run of
# consecutive elements a shim transfer moves, is a whole number of them.
TRANSFER_BYTES = 4

# The bytes of stack each core is given (poot-npu CORE_STACK_BYTES, which every core object is held to before
# it is linked). IRON's default, passed to every worker so that the two cannot drift.
CORE_STACK_BYTES = 1024

# The kernel name aiecc gives the one kernel of the xclbin; poot-npu's IRON_KERNEL_NAME pins the same.
XCLBIN_KERNEL_NAME = "MLIR_AIE"

SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
OBJECT_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.o\Z")
# The first line of Peano's `clang --version`, which states the source revision it was built from.
CLANG_REVISION = re.compile(r"clang version \S+ \(\S+ (?P<revision>[0-9a-f]{40})\)\Z")


class DriverError(Exception):
    """A request the driver refuses or a tool step that failed; reported on stderr, exit status 1."""


def peano_dir():
    path = os.environ.get("PEANO_INSTALL_DIR")
    if not path or not os.path.isdir(path):
        raise DriverError("PEANO_INSTALL_DIR names no directory: run through the flake's poot-aie-link")
    return path


def content(path):
    """A file's content: FNV-1a (64 bit) of its bytes, as poot-npu's `fnv1a_bytes` computes it."""
    with open(path, "rb") as handle:
        data = handle.read()
    digest = 0xCBF29CE484222325
    for byte in data:
        digest = (digest ^ byte) * 0x100000001B3 % (1 << 64)
    return f"{digest:016x}"


def revision():
    """This driver's revision: the content of its own source. poot-npu is built with the source of the one driver
    it runs and refuses a driver that states another revision (its aie_compile/driver.rs): nobody bumps a number,
    and any change to this file is another driver."""
    return content(__file__)


def peano_revision(clang_version_line):
    """The source revision Peano's `clang --version` states, or a refusal: poot-npu holds it to its pin."""
    stated = CLANG_REVISION.search(clang_version_line)
    if not stated:
        raise DriverError(f"Peano's clang states no source revision: {clang_version_line!r}")
    return stated["revision"]


def version_line():
    """The driver's revision and the tools it runs, which poot-npu holds to `aie-toolchain.pin`: the mlir-aie
    release, Peano's source revision and the content of Peano's `llc`, which `$POOT_AIE_LLC` has to be."""
    mlir_aie = importlib.metadata.version("mlir-aie")
    tools = os.path.join(peano_dir(), "bin")
    clang = os.path.join(tools, "clang")
    first = subprocess.run([clang, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    llc = os.path.join(tools, "llc")
    if not os.path.isfile(llc):
        raise DriverError(f"Peano has no llc at {llc}")
    return f"poot-aie-link {revision()}; mlir-aie {mlir_aie}; peano {peano_revision(first)}; llc {content(llc)}"


def parse_recipe(text):
    """The recipe's canonical text (`tag[len]=value` lines under a versioned header) as a dict.

    `tile`, `fifo`, `arena`, `binding`, `object`, `carried` and `last` repeat; the rest are singletons. A length prefix that
    does not match its value is a refusal: the recipe is length-tagged so a truncated or re-flowed file is
    detected, not interpreted.
    """
    repeated = ("tile", "fifo", "arena", "binding", "object", "carried", "last")
    lines = text.split("\n")
    if lines[0] != RECIPE_HEADER:
        raise DriverError(f"recipe header is {lines[0]!r}, expected {RECIPE_HEADER!r}")
    out = {tag: [] for tag in repeated}
    for line in lines[1:]:
        if not line:
            continue
        tag, sep, rest = line.partition("[")
        length, sep2, value = rest.partition("]=")
        if not sep or not sep2 or not length.isdigit() or int(length) != len(value):
            raise DriverError(f"malformed recipe line: {line!r}")
        if tag in repeated:
            out[tag].append(value)
        elif tag in out:
            raise DriverError(f"duplicate recipe field {tag!r}")
        else:
            out[tag] = value
    for tag in ("target", "invocations"):
        if tag not in out:
            raise DriverError(f"recipe has no {tag!r} field")
    return out


def kv(value):
    """`a=1;b=2` as a dict (values are not split further)."""
    pairs = {}
    for part in value.split(";"):
        key, sep, val = part.partition("=")
        if not sep:
            raise DriverError(f"malformed recipe record: {value!r}")
        pairs[key] = val
    return pairs


def need(record, key, what):
    """`record[key]` or a refusal naming the record that lacks it."""
    if key not in record:
        raise DriverError(f"{what} has no {key!r} field")
    return record[key]


def integer(record, key, what, minimum=0):
    """`record[key]` as an integer >= `minimum`, or a refusal (never a traceback)."""
    raw = need(record, key, what)
    return as_integer(raw, f"{what}: {key}", minimum)


def as_integer(raw, what, minimum=0):
    if not raw.isascii() or not raw.isdigit() or int(raw) < minimum:
        raise DriverError(f"{what} is {raw!r}, expected an integer >= {minimum}")
    return int(raw)


def parse_dims(raw, what):
    """The extents of a `[2, 3]`-spelled dimension list; `[]` is a scalar's."""
    if not (raw.startswith("[") and raw.endswith("]")):
        raise DriverError(f"{what}: dims {raw!r} is not a list")
    dims = []
    for part in raw[1:-1].split(",") if raw != "[]" else []:
        part = part.strip()
        if not part.isascii() or not part.isdigit():
            raise DriverError(f"{what}: dimension {part!r} is not an integer")
        dims.append(int(part))
    return dims


def known_element(element, what):
    """`element`, or a refusal of one the core ABI does not move."""
    if element not in ELEMENTS:
        raise DriverError(f"{what}: {element} is not an element the core ABI moves")
    return element


def transfer_elements(element):
    """The elements of one transfer unit."""
    return TRANSFER_BYTES // ELEMENTS[element][1]


def whole_units(window, unit):
    """Whether every run of consecutive elements the window moves starts and ends on a multiple of `unit`
    elements (poot-npu's DmaWindow::moves_whole_units): the offset and every outer stride are multiples of it,
    and the innermost loop moves consecutive elements, a multiple of it."""
    if unit == 1:
        return True
    loops = window_loops(window)[::-1]
    if not loops:
        return False
    (size, stride), outer = loops[0], loops[1:]
    return stride == 1 and size % unit == 0 and window[0] % unit == 0 and all(s % unit == 0 for _, s in outer)


def dtype(element):
    """The numpy scalar type IRON is given for `element`."""
    name = ELEMENTS[element][0]
    if name == "bfloat16":
        from ml_dtypes import bfloat16

        return bfloat16
    import numpy as np

    return getattr(np, name)


def shim_loops(sizes, strides):
    """The (sizes, strides) the shim transfer is given: the window's loops of more than one element, outermost
    first (poot-npu's DmaWindow::loops, which its limits count), padded to four with loops of one.
    aiecc counts a loop of one element left between two others as a loop of its own: a three-loop transfer
    then repeats as a four-loop one, whose outermost loop past 64 delivers wrong elements without a fault
    (measured on XDNA2, POOT-1665). Loops of one in front change nothing. An outermost loop with stride 0 is
    the shim's hardware repeat (sizes[0]): aiecc refuses stride 0 on dims 1..3, so it stays at position 0 and
    the inner positive-stride loops right-align into positions 1..4."""
    loops = [(size, stride) for size, stride in zip(sizes, strides) if size != 1]
    if loops and loops[0][1] == 0:
        padded = [loops[0]] + [(1, 0)] * (len(sizes) - len(loops)) + loops[1:]
    else:
        padded = [(1, 0)] * (len(sizes) - len(loops)) + loops
    return [size for size, _ in padded], [stride for _, stride in padded]


def parse_loops(raw, what, minimum):
    """The four values of a `1x2x3x4`-spelled window loop list, outermost first."""
    values = [as_integer(v, what, minimum) for v in raw.split("x")]
    if len(values) != 4:
        raise DriverError(f"{what} is {raw!r}, expected four values")
    return values


# Whether drains write an element twice is decided from their loops (poot-npu's aie_overlap.rs, the same
# method): a window is `offset + sum(i * s)` for `i < n`, so repeating an element and two windows meeting are
# both "has sum(s * x) == target a solution with each integer x in its range". Nothing is listed per element.
# Past two interleaving strides the search walks loops, and the walks nest, one level for each further one; the
# recipes poot-npu's planner writes never walk. Python integers do not overflow, unlike the i128 of the Rust.


def window_loops(window):
    """The window's loops of more than one element, as (size, stride)."""
    _, sizes, strides = window
    return [(size, stride) for size, stride in zip(sizes, strides) if size != 1]


def search(terms, target):
    """A u in 0..=most for each (stride, most) of `terms`, longest stride first, with sum(stride * u) == target,
    or None."""
    if not terms:
        return [] if target == 0 else None
    (stride, most), rest = terms[0], terms[1:]
    # the first unknown leaves the others something they can reach, and a multiple of what their strides share
    reach = sum(s * m for s, m in rest)
    low = max(0, -((reach - target) // stride))
    high = min(most, target // stride)
    divisor = math.gcd(*(s for s, _ in rest))
    first, step = low, 1
    if divisor:
        common = math.gcd(stride, divisor)
        if target % common:
            return None
        step = divisor // common
        residue = (target // common) * pow(stride // common, -1, step) % step
        first = low + (residue - low) % step
    for u in range(first, high + 1, step):
        found = search(rest, target - stride * u)
        if found is not None:
            return [u, *found]
    return None


def solve(unknowns, target):
    """A value for each (stride, min, max) of `unknowns` with sum(stride * x) == target, or None."""
    order = sorted(range(len(unknowns)), key=lambda i: -unknowns[i][0])
    terms = [(unknowns[i][0], unknowns[i][2] - unknowns[i][1]) for i in order]
    found = search(terms, target - sum(stride * low for stride, low, _ in unknowns))
    if found is None:
        return None
    values = [0] * len(unknowns)
    for i, above_min in zip(order, found):
        values[i] = unknowns[i][1] + above_min
    return values


def element_at(offset, unknowns, difference):
    """The element the first of two index tuples with these differences reaches, each index as small as it may be."""
    return offset + sum(stride * max(x, 0) for (stride, _, _), x in zip(unknowns, difference))


def repeated(window):
    """An element `window` moves twice, or None."""
    offset, loops = window[0], window_loops(window)
    for index, (_, stride) in enumerate(loops):
        if stride == 0:
            return offset
        if any(other == stride for _, other in loops[:index]):
            return offset + stride
    # two index tuples differ last in some loop k: positive there, anything before it, zero after
    for k in range(len(loops)):
        unknowns = [(stride, 1 if i == k else 1 - size, size - 1) for i, (size, stride) in enumerate(loops[: k + 1])]
        difference = solve(unknowns, 0)
        if difference is not None:
            return element_at(offset, unknowns, difference)
    return None


def shared(a, b):
    """An element both `a` and `b` move, neither repeating one of its own, or None."""
    # loops of one stride merge into the difference of their two indices
    ranges = {stride: [0, size - 1] for size, stride in window_loops(a)}
    for size, stride in window_loops(b):
        ranges.setdefault(stride, [0, 0])[0] -= size - 1
    unknowns = [(stride, low, high) for stride, (low, high) in ranges.items()]
    difference = solve(unknowns, b[0] - a[0])
    return None if difference is None else element_at(a[0], unknowns, difference)


def drained_twice(windows):
    """An element two of `windows` both move, or one of them moves twice; None when each moves once."""
    for index, window in enumerate(windows):
        element = repeated(window)
        if element is None:
            element = next((e for e in (shared(earlier, window) for earlier in windows[:index]) if e is not None), None)
        if element is not None:
            return element
    return None


def parse_end(raw, what):
    """A FIFO end: `host.<binding>.<offset>.<sizes>.<strides>` or `tile.<tile>.<port>`, as a tuple."""
    parts = raw.split(".")
    if parts[0] == "host" and len(parts) == 5:
        return (
            "host",
            as_integer(parts[1], f"{what}: host binding"),
            (
                as_integer(parts[2], f"{what}: window offset"),
                tuple(parse_loops(parts[3], f"{what}: window size", 1)),
                tuple(parse_loops(parts[4], f"{what}: window stride", 0)),
            ),
        )
    if parts[0] == "tile" and len(parts) == 3:
        return ("tile", as_integer(parts[1], f"{what}: tile"), as_integer(parts[2], f"{what}: port"))
    raise DriverError(f"{what}: end {raw!r} is neither host.<binding>.<offset>.<sizes>.<strides> nor tile.<tile>.<port>")


def check_recipe(recipe, platform, objects_dir=None):
    """The validated region the recipe describes: `(arenas, bindings, tiles, fifos, objects)`. Each tile is
    `{"ports": [..], "steps": n, "scratch": [..]}` and each of `objects` is
    `{"first": obj, "carried": obj or None, "last": obj or None}`.

    Every refusal here is the driver's own, raised before the toolchain is touched. Passing `objects_dir`
    also checks that each tile's object file exists in it.
    """
    # The target's canonical text is `aie:isa=aie2p:platform=npu2:abi=2`.
    head, _, fields = recipe["target"].partition(":")
    if head != "aie":
        raise DriverError(f"recipe target {recipe['target']!r} is not an AIE target")
    target = kv(fields.replace(":", ";"))
    if target.get("platform") != platform:
        raise DriverError(f"recipe targets platform {target.get('platform')!r}, driver was asked for {platform!r}")
    if recipe["invocations"] != "1":
        raise DriverError(f"only a single finite invocation is supported, recipe has {recipe['invocations']}")
    if not recipe["tile"]:
        raise DriverError("recipe has no tile")
    if not recipe["fifo"]:
        raise DriverError("recipe has no fifo")

    arenas = []
    for index, raw in enumerate(recipe["arena"]):
        what = f"arena {index}"
        arena = kv(raw)
        if integer(arena, "index", what) != index:
            raise DriverError(f"{what} is out of order (index {arena['index']})")
        access = need(arena, "access", what)
        if access not in ("Read", "Write"):
            raise DriverError(f"{what}: unknown access {access!r}")
        element = known_element(need(arena, "elem", what), what)
        arenas.append({"access": access, "element": element, "elements": integer(arena, "elements", what, minimum=1)})
    if not arenas:
        raise DriverError("recipe has no arena")

    bindings = []
    for index, raw in enumerate(recipe["binding"]):
        what = f"binding {index}"
        binding = kv(raw)
        if integer(binding, "index", what) != index:
            raise DriverError(f"{what} is out of order (index {binding['index']})")
        element = known_element(need(binding, "element", what), what)
        access = need(binding, "access", what)
        arena_index = integer(binding, "arena", what)
        if arena_index >= len(arenas):
            raise DriverError(f"{what}: arena {arena_index} does not exist; the recipe has {len(arenas)}")
        arena = arenas[arena_index]
        if arena["access"] != access or arena["element"] != element:
            raise DriverError(f"{what}: {access} {element} does not belong to arena {arena_index} ({arena['access']} {arena['element']})")
        dims = parse_dims(need(binding, "dims", what), what)
        innermost = dims[-1] if dims else 1
        if innermost % transfer_elements(element):
            raise DriverError(f"{what}: an innermost extent of {innermost} {element} elements is not a whole number of {TRANSFER_BYTES}-byte transfers")
        elems = math.prod(dims)
        offset = integer(binding, "offset", what)
        if offset + elems > arena["elements"]:
            raise DriverError(f"{what}: offset {offset} and {elems} elements run past arena {arena_index} ({arena['elements']} elements)")
        if integer(binding, "accessed", what) > elems:
            raise DriverError(f"{what}: accessed {binding['accessed']} exceeds the binding's {elems} elements")
        bindings.append({"access": access, "element": element, "arena": arena_index, "offset": offset, "elems": elems})
    if not bindings:
        raise DriverError("recipe has no binding")

    tiles = []
    for index, raw in enumerate(recipe["tile"]):
        what = f"tile {index}"
        tile = kv(raw)
        if integer(tile, "index", what) != index:
            raise DriverError(f"{what} is out of order (index {tile['index']})")
        ports = need(tile, "ports", what)
        listed = [as_integer(p, f"{what}: port", 0) for p in ports.split(",")] if ports else []
        if not listed:
            raise DriverError(f"{what} has no port")
        scratch = []
        if "scratch" in tile and tile["scratch"]:
            for entry in tile["scratch"].split(","):
                raw_elems, sep, raw_elem = entry.partition(":")
                if not sep:
                    raise DriverError(f"{what}: malformed scratch {entry!r}")
                elem = known_element(raw_elem, f"{what}: scratch")
                elems = as_integer(raw_elems, f"{what}: scratch elements", 1)
                if elems % transfer_elements(elem):
                    raise DriverError(
                        f"{what}: scratch of {elems} {elem} elements is not whole {TRANSFER_BYTES}-byte transfers"
                    )
                scratch.append({"elems": elems, "element": elem})
        tiles.append({"ports": listed, "steps": integer(tile, "steps", what, minimum=1), "scratch": scratch})

    fifos = []
    host_ends = [0] * len(bindings)
    drains = [[] for _ in bindings]
    claimed = [[0] * len(tile["ports"]) for tile in tiles]
    stray = None
    for index, raw in enumerate(recipe["fifo"]):
        what = f"fifo {index}"
        fifo = kv(raw)
        if integer(fifo, "index", what) != index:
            raise DriverError(f"{what} is out of order (index {fifo['index']})")
        element = known_element(need(fifo, "elem", what), what)
        unit = transfer_elements(element)
        elems = integer(fifo, "elems", what, minimum=1)
        if elems % unit:
            raise DriverError(f"{what}: buffers of {elems} {element} elements are not whole {TRANSFER_BYTES}-byte transfers")
        depth = integer(fifo, "depth", what, minimum=1)
        per_run = integer(fifo, "per_run", what, minimum=1)
        producer = parse_end(need(fifo, "producer", what), what)
        consumers = [parse_end(c, what) for c in need(fifo, "consumers", what).split(",") if c]
        if not consumers:
            raise DriverError(f"{what} has no consumer")
        if producer[0] == "host" and any(c[0] == "host" for c in consumers):
            raise DriverError(f"{what} runs from the host to the host")
        for end in (producer, *consumers):
            if end[0] == "host":
                if end[1] >= len(bindings):
                    raise DriverError(f"{what}: host binding {end[1]} does not exist; the recipe has {len(bindings)}")
                binding = bindings[end[1]]
                fills = end is producer
                if fills != (binding["access"] == "Read"):
                    raise DriverError(f"{what}: host binding {end[1]} is {binding['access']}, contradicting the FIFO's direction")
                offset, sizes, strides = end[2]
                moved = sizes[0] * sizes[1] * sizes[2] * sizes[3]
                if moved != elems * per_run or binding["element"] != element:
                    raise DriverError(f"{what}: the window on host binding {end[1]} does not move the FIFO's {elems * per_run} {element} elements")
                if not whole_units(end[2], unit):
                    raise DriverError(f"{what}: the window on host binding {end[1]} does not move {element} elements in whole {TRANSFER_BYTES}-byte transfers")
                if offset + sum((size - 1) * stride for size, stride in zip(sizes, strides)) >= binding["elems"]:
                    raise DriverError(f"{what}: the window reaches outside host binding {end[1]} of {binding['elems']} elements")
                if any(stride == 0 for _, stride in window_loops(end[2])[1:]):
                    raise DriverError(f"{what}: host binding {end[1]} has a zero stride on an inner loop")
                host_ends[end[1]] += 1
                if not fills:
                    drains[end[1]].append(end[2])
            else:
                _, tile, port = end
                if tile >= len(tiles):
                    raise DriverError(f"{what}: tile {tile} port {port} does not exist")
                n_ports = len(tiles[tile]["ports"])
                if n_ports <= port < n_ports + len(tiles[tile]["scratch"]):
                    raise DriverError(f"{what}: tile {tile} port {port} is a scratch buffer and takes no FIFO")
                if port >= n_ports:
                    raise DriverError(f"{what}: tile {tile} port {port} does not exist")
                if tiles[tile]["ports"][port] == index:
                    claimed[tile][port] += 1
                elif stray is None:
                    stray = f"{what} names tile {tile} port {port}, which the tile wires to another fifo"
        fifos.append({"element": element, "elems": elems, "depth": depth, "per_run": per_run, "producer": producer, "consumers": consumers})
    for binding, count in enumerate(host_ends):
        if count == 0:
            raise DriverError(f"binding {binding} is the host end of no FIFO")
        if bindings[binding]["access"] == "Write":
            drained = sum(sizes[0] * sizes[1] * sizes[2] * sizes[3] for _, sizes, _ in drains[binding])
            if drained != bindings[binding]["elems"]:
                raise DriverError(f"written binding {binding}: its windows drain {drained} of {bindings[binding]['elems']} elements")
            # with as many elements as the binding holds, drains that never meet move each exactly once
            element = drained_twice(drains[binding])
            if element is not None:
                raise DriverError(f"written binding {binding}: element {element} is drained twice")
    for tile, placed in enumerate(tiles):
        streams = 0
        for port, fifo in enumerate(placed["ports"]):
            if fifo >= len(fifos):
                raise DriverError(f"tile {tile} port {port} lists fifo {fifo}, which the recipe does not have")
            if claimed[tile][port] != 1:
                raise DriverError(f"tile {tile} port {port} is wired by {claimed[tile][port]} FIFO ends, not one")
            per_run = fifos[fifo]["per_run"]
            if per_run != 1:
                if per_run != placed["steps"]:
                    raise DriverError(f"tile {tile} port {port} moves {per_run} buffers in a program of {placed['steps']} steps")
                streams += 1
        if placed["steps"] > 1 and streams == 0:
            raise DriverError(f"tile {tile} runs {placed['steps']} steps and no port of it is streamed")

    if stray is not None:
        raise DriverError(stray)

    def object_line(raw, what):
        obj = kv(raw)
        tile = integer(obj, "tile", what)
        file = need(obj, "file", what)
        if not OBJECT_FILE.match(file):
            raise DriverError(f"{what}: file {file!r} is not a plain object file name")
        symbol = need(obj, "symbol", what)
        if not SYMBOL.match(symbol):
            raise DriverError(f"{what}: symbol {symbol!r} is not a C identifier")
        if objects_dir is not None and not os.path.isfile(os.path.join(objects_dir, file)):
            raise DriverError(f"{what}: {file!r} is not in the objects directory")
        return tile, {"file": file, "symbol": symbol}

    objects = []
    for index, raw in enumerate(recipe["object"]):
        tile, obj = object_line(raw, f"object {index}")
        if tile != index:
            raise DriverError(f"object {index} is out of order (tile {tile})")
        objects.append({"first": obj, "carried": None, "last": None})
    if len(objects) != len(tiles):
        raise DriverError(f"recipe has {len(objects)} objects for {len(tiles)} tiles")
    for index, raw in enumerate(recipe["carried"]):
        tile, obj = object_line(raw, f"carried object {index}")
        if tile >= len(tiles) or objects[tile]["carried"] is not None:
            raise DriverError(f"carried object {index} names tile {tile}, which has none to take")
        objects[tile]["carried"] = obj
    for index, raw in enumerate(recipe["last"]):
        tile, obj = object_line(raw, f"last object {index}")
        if tile >= len(tiles) or objects[tile]["last"] is not None:
            raise DriverError(f"last object {index} names tile {tile}, which has none to take")
        objects[tile]["last"] = obj
    for tile, placed in enumerate(tiles):
        if objects[tile]["last"] is not None and placed["steps"] == 1:
            raise DriverError(f"tile {tile} runs 1 step; it takes no last object")
        if objects[tile]["carried"] is not None and placed["steps"] == 1:
            raise DriverError(f"tile {tile} runs 1 step; it takes no carried object")
        if objects[tile]["carried"] is not None and objects[tile]["last"] is not None and placed["steps"] == 2:
            raise DriverError(f"tile {tile} runs 2 steps with a last object; it takes no carried object")
    return arenas, bindings, tiles, fifos, objects


def link(platform, objects_dir, recipe_path, xclbin_path, insts_path):
    if platform not in PLATFORMS:
        raise DriverError(f"unsupported platform {platform!r}; supported: {', '.join(PLATFORMS)}")
    with open(recipe_path, encoding="utf-8") as handle:
        recipe = parse_recipe(handle.read())
    arenas, bindings, tiles, fifos, objects = check_recipe(recipe, platform, objects_dir)

    # The IRON imports are deferred: --version/--platforms must not need the compiler stack.
    import numpy as np
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2
    from aie.utils.compile import compile_mlir_module

    device = {"NPU2": NPU2}[PLATFORMS[platform]]()

    with tempfile.TemporaryDirectory(prefix="poot-aie-link-") as work:
        # aiecc resolves a core's `link_with` object relative to its working directory.
        for programs in objects:
            for obj in (programs["first"], programs["carried"], programs["last"]):
                if obj is not None:
                    shutil.copyfile(os.path.join(objects_dir, obj["file"]), os.path.join(work, obj["file"]))

        def fifo_type(fifo):
            return np.ndarray[(fifo["elems"],), np.dtype[dtype(fifo["element"])]]

        object_fifos = [ObjectFifo(fifo_type(f), name=f"v{i}", depth=f["depth"]) for i, f in enumerate(fifos)]

        # One worker per tile. The core ABI (poot-npu CORE_ABI_REVISION 2): interleaved (ptr, i32 len)
        # pairs in body-parameter order, one pair per port, each length in elements of the port's FIFO.
        workers = []
        kernels = {}
        for index, tile in enumerate(tiles):
            ports = tile["ports"]
            scratch = tile["scratch"]
            kernel_args = []
            for fifo_index in ports:
                kernel_args += [fifo_type(fifos[fifo_index]), np.int32]
            scratch_bufs = []
            scratch_lengths = []
            for s_idx, s in enumerate(scratch):
                s_ty = np.ndarray[(s["elems"],), np.dtype[dtype(s["element"])]]
                kernel_args += [s_ty, np.int32]
                scratch_bufs.append(Buffer(s_ty, name=f"s{index}_{s_idx}"))
                scratch_lengths.append(s["elems"])

            # One kernel per core object: the symbol is global to the IRON module, so tiles that run the
            # same body share it. (Same object, same body, same ports: the types agree.)
            def kernel(obj, kernel_args=kernel_args):
                if obj["file"] not in kernels:
                    kernels[obj["file"]] = Kernel(obj["symbol"], obj["file"], arg_types=kernel_args)
                return kernels[obj["file"]]

            programs = [kernel(objects[index]["first"])]
            has_carried = objects[index]["carried"] is not None
            has_last = objects[index]["last"] is not None
            if has_carried:
                programs.append(kernel(objects[index]["carried"]))
            if has_last:
                programs.append(kernel(objects[index]["last"]))
            handles = []
            for port, fifo_index in enumerate(ports):
                if fifos[fifo_index]["producer"] == ("tile", index, port):
                    handles.append(object_fifos[fifo_index].prod())
                else:
                    handles.append(object_fifos[fifo_index].cons())
            lengths = [fifos[fifo_index]["elems"] for fifo_index in ports]
            streamed = [fifos[fifo_index]["per_run"] != 1 for fifo_index in ports]

            # A held port's buffer is acquired before the first step and released after the last; a streamed
            # port takes a new one every step. Tile-local scratch buffers persist across all steps.
            def core_body(
                *handles_and_kernels,
                lengths=lengths,
                scratch_lengths=scratch_lengths,
                streamed=streamed,
                steps=tile["steps"],
                has_carried=has_carried,
                has_last=has_last,
            ):
                n_ports = len(lengths)
                n_scratch = len(scratch_lengths)
                core_handles = handles_and_kernels[:n_ports]
                core_scratches = handles_and_kernels[n_ports : n_ports + n_scratch]
                funcs = handles_and_kernels[n_ports + n_scratch :]
                first_fn = funcs[0]
                carried_fn = funcs[1] if has_carried else None
                last_fn = funcs[1 + int(has_carried)] if has_last else None
                held = {port: handle.acquire(1) for port, handle in enumerate(core_handles) if not streamed[port]}

                def step(func):
                    elements = [
                        handle.acquire(1) if streamed[port] else held[port]
                        for port, handle in enumerate(core_handles)
                    ]
                    call = []
                    for element, length in zip(elements, lengths):
                        call += [element, length]
                    for s_buf, s_len in zip(core_scratches, scratch_lengths):
                        call += [s_buf, s_len]
                    func(*call)
                    for port, handle in enumerate(core_handles):
                        if streamed[port]:
                            handle.release(1)

                if steps == 1:
                    step(first_fn)
                elif last_fn is not None:
                    step(first_fn)
                    if steps > 2:
                        mid_fn = carried_fn if carried_fn is not None else first_fn
                        for _ in range_(steps - 2):
                            step(mid_fn)
                    step(last_fn)
                elif carried_fn is not None:
                    step(first_fn)
                    for _ in range_(steps - 1):
                        step(carried_fn)
                else:
                    for _ in range_(steps):
                        step(first_fn)
                for port, handle in enumerate(core_handles):
                    if not streamed[port]:
                        handle.release(1)

            workers.append(
                Worker(core_body, fn_args=[*handles, *scratch_bufs, *programs], stack_size=CORE_STACK_BYTES)
            )

        # The host side: one shim transfer per host end, a window of its binding at the arena offset.
        arena_types = [np.ndarray[(a["elements"],), np.dtype[dtype(a["element"])]] for a in arenas]
        transfers = []
        runtime_handles = []
        for fifo_index, fifo in enumerate(fifos):
            of = object_fifos[fifo_index]
            if fifo["producer"][0] == "host":
                transfers.append((True, bindings[fifo["producer"][1]], fifo["producer"][2]))
                runtime_handles.append(of.prod())
            for end in fifo["consumers"]:
                if end[0] == "host":
                    transfers.append((False, bindings[end[1]], end[2]))
                    runtime_handles.append(of.cons())

        def sequence(*args):
            buffers, handles = args[: len(arenas)], args[len(arenas) :]
            for (fills, binding, (offset, sizes, strides)), handle in zip(transfers, handles):
                tap = TensorAccessPattern(
                    (1, arenas[binding["arena"]]["elements"]),
                    binding["offset"] + offset,
                    *shim_loops(sizes, strides),
                )
                if fills:
                    handle.fill(buffers[binding["arena"]], tap=tap)
                else:
                    handle.drain(buffers[binding["arena"]], tap=tap, wait=True)

        rt = Runtime(sequence, [*arena_types, *runtime_handles])
        module = Program(device, rt, workers=workers).resolve_program()

        compile_mlir_module(
            module,
            insts_path=os.path.abspath(insts_path),
            xclbin_path=os.path.abspath(xclbin_path),
            work_dir=work,
        )
    for output, name in ((xclbin_path, "xclbin"), (insts_path, "instruction stream")):
        if not os.path.isfile(output) or os.path.getsize(output) == 0:
            raise DriverError(f"aiecc reported success but wrote no {name}")


def check_overlap_against_listing():
    """`drained_twice` against listing every element, over random windows that collide and interleave."""
    draw = random.Random(1283)
    outcomes = [0, 0]
    for case in range(6000):
        strides = (4, 12, 60)[case % 3]
        windows = [
            (draw.randrange(12), tuple(draw.choice((1, 1, 2, 3, 4)) for _ in range(4)), tuple(draw.randrange(strides) for _ in range(4)))
            for _ in range(draw.randrange(1, 4))
        ]
        moved = [
            offset + sum(i * s for i, s in zip(index, steps))
            for offset, sizes, steps in windows
            for index in itertools.product(*(range(n) for n in sizes))
        ]
        twice = {e for e, count in collections.Counter(moved).items() if count > 1}
        element = drained_twice(windows)
        assert (element is None and not twice) or element in twice, f"case {case}: {element} for {windows}, twice: {twice}"
        outcomes[element is None] += 1
    assert min(outcomes) > 500, outcomes


def self_test():
    """Every parse/validation refusal, and the happy path, on pure text (stdlib only; no toolchain)."""

    def field(tag, value):
        return f"{tag}[{len(value)}]={value}\n"

    def recipe(
        target="aie:isa=aie2p:platform=npu2:abi=2",
        invocations="1",
        tiles=None,
        fifos=None,
        arenas=None,
        bindings=None,
        objects=None,
        header=RECIPE_HEADER + "\n",
    ):
        # Two tiles: tile 0 adds host bindings 0 and 1 into the link fifo 2 (never host-visible); tile 1
        # adds that link to host binding 2's fifo and writes host binding 3.
        tiles = tiles if tiles is not None else ["index=0;ports=0,1,2;steps=1", "index=1;ports=2,3,4;steps=1"]
        fifos = fifos if fifos is not None else [
            "index=0;producer=host.0.0.1x1x1x6.0x0x0x1;consumers=tile.0.0;depth=2;elems=6;per_run=1;elem=F32",
            "index=1;producer=host.1.0.1x1x1x6.0x0x0x1;consumers=tile.0.1;depth=2;elems=6;per_run=1;elem=F32",
            "index=2;producer=tile.0.2;consumers=tile.1.0;depth=2;elems=6;per_run=1;elem=F32",
            "index=3;producer=host.2.0.1x1x1x6.0x0x0x1;consumers=tile.1.1;depth=2;elems=6;per_run=1;elem=F32",
            "index=4;producer=tile.1.2;consumers=host.3.0.1x1x1x6.0x0x0x1;depth=2;elems=6;per_run=1;elem=F32",
        ]
        arenas = arenas if arenas is not None else [
            "index=0;access=Read;elem=F32;elements=18",
            "index=1;access=Write;elem=F32;elements=6",
        ]
        bindings = bindings if bindings is not None else [
            "index=0;element=F32;dtype=F32;layout=Dense;access=Read;dims=[2, 3];accessed=6;arena=0;offset=0",
            "index=1;element=F32;dtype=F32;layout=Dense;access=Read;dims=[2, 3];accessed=6;arena=0;offset=6",
            "index=2;element=F32;dtype=F32;layout=Dense;access=Read;dims=[2, 3];accessed=6;arena=0;offset=12",
            "index=3;element=F32;dtype=F32;layout=Dense;access=Write;dims=[2, 3];accessed=6;arena=1;offset=0",
        ]
        objects = objects if objects is not None else [
            "tile=0;file=core-a.o;symbol=poot_seq_binary",
            "tile=1;file=core-b.o;symbol=poot_seq_binary",
        ]
        text = header + field("target", target) + field("invocations", invocations)
        text += "".join(field("tile", t) for t in tiles) + "".join(field("fifo", f) for f in fifos)
        text += "".join(field("arena", a) for a in arenas) + "".join(field("binding", b) for b in bindings)
        text += "".join(field("object", o) for o in objects)
        return text

    def refused(text, platform="npu2", needle=""):
        try:
            check_recipe(parse_recipe(text), platform)
        except DriverError as error:
            assert needle in str(error), f"{needle!r} not in {str(error)!r}"
            return
        raise AssertionError(f"accepted a recipe that must be refused ({needle!r})")

    arenas, bindings, tiles, fifos, objects = check_recipe(parse_recipe(recipe()), "npu2")
    assert len(arenas) == 2 and arenas[0]["elements"] == 18 and arenas[1]["access"] == "Write"
    assert [b["offset"] for b in bindings] == [0, 6, 12, 0]
    assert [t["ports"] for t in tiles] == [[0, 1, 2], [2, 3, 4]]
    assert fifos[2]["producer"] == ("tile", 0, 2) and fifos[2]["consumers"] == [("tile", 1, 0)]
    assert fifos[4]["consumers"] == [("host", 3, (0, (1, 1, 1, 6), (0, 0, 0, 1)))]
    assert objects[1]["first"]["file"] == "core-b.o" and objects[1]["carried"] is None

    # A loop of one between two others goes to the front, where it is no loop; one already there stays.
    # An outermost loop with stride 0 stays at position 0 (the hardware repeat dimension).
    assert shim_loops((128, 1, 512, 8), (8192, 8, 16, 1)) == ([1, 128, 512, 8], [0, 8192, 16, 1])
    assert shim_loops((1, 4, 64, 16), (0, 16, 64, 1)) == ([1, 4, 64, 16], [0, 16, 64, 1])
    assert shim_loops((4, 2, 512, 8), (8192, 8, 16, 1)) == ([4, 2, 512, 8], [8192, 8, 16, 1])
    assert shim_loops((1, 1, 1, 1), (0, 0, 0, 1)) == ([1, 1, 1, 1], [0, 0, 0, 0])
    assert shim_loops((14, 1, 1, 16384), (0, 0, 0, 1)) == ([14, 1, 1, 16384], [0, 0, 0, 1])
    assert shim_loops((1, 1, 14, 16384), (0, 0, 0, 1)) == ([14, 1, 1, 16384], [0, 0, 0, 1])
    assert shim_loops((14, 1, 64, 256), (0, 0, 256, 1)) == ([14, 1, 64, 256], [0, 0, 256, 1])

    good = recipe().split("\n")
    refused(recipe(header="poot-aie-recipe-v3\n"), needle="recipe header")
    refused(recipe().replace("target[33]", "target[34]"), needle="malformed recipe line")
    refused(recipe() + field("target", "aie:x"), needle="duplicate recipe field")
    refused("\n".join(l for l in good if not l.startswith("invocations")), needle="no 'invocations'")
    refused(recipe(), platform="npu1", needle="recipe targets platform")
    refused(recipe(target="gpu:isa=x"), needle="not an AIE target")
    refused(recipe(invocations="2"), needle="single finite invocation")
    refused(recipe(tiles=[]), needle="no tile")
    refused(recipe(fifos=[]), needle="no fifo")
    refused(recipe(arenas=[]), needle="no arena")
    refused(recipe(bindings=[]), needle="no binding")
    # tiles
    refused(recipe(tiles=["index=1;ports=0,1,2;steps=1", "index=1;ports=2,3,4;steps=1"]), needle="out of order")
    refused(recipe(tiles=["index=0;ports=;steps=1", "index=1;ports=2,3,4;steps=1"]), needle="has no port")
    refused(recipe(tiles=["index=0;ports=0,1,x;steps=1", "index=1;ports=2,3,4;steps=1"]), needle="port is 'x'")
    refused(recipe(tiles=["index=0;ports=0,1,9;steps=1", "index=1;ports=2,3,4;steps=1"]), needle="lists fifo 9")
    refused(recipe(tiles=["index=0;ports=0,1;steps=1", "index=1;ports=2,3,4;steps=1"]), needle="tile 0 port 2 does not exist")
    # tile scratch
    _, _, scratch_tiles, _, _ = check_recipe(
        parse_recipe(recipe(tiles=["index=0;ports=0,1,2;steps=1;scratch=1:I32", "index=1;ports=2,3,4;steps=1"])),
        "npu2",
    )
    assert scratch_tiles[0]["scratch"] == [{"elems": 1, "element": "I32"}]
    assert scratch_tiles[1]["scratch"] == []
    refused(
        recipe(tiles=["index=0;ports=0,1,2;steps=1;scratch=0:I32", "index=1;ports=2,3,4;steps=1"]),
        needle="expected an integer >= 1",
    )
    refused(
        recipe(tiles=["index=0;ports=0,1,2;steps=1;scratch=1:Bf16", "index=1;ports=2,3,4;steps=1"]),
        needle="not whole 4-byte transfers",
    )
    refused(
        recipe(tiles=["index=0;ports=0,1,2;steps=1;scratch=bad", "index=1;ports=2,3,4;steps=1"]),
        needle="malformed scratch",
    )
    # A FIFO end naming a tile's scratch parameter slot is refused.
    refused(
        recipe(
            tiles=["index=0;ports=0,1,2;steps=1;scratch=6:F32", "index=1;ports=2,3,4;steps=1"],
            fifos=[
                "index=0;producer=host.0.0.1x1x1x6.0x0x0x1;consumers=tile.0.0,tile.0.3;depth=2;elems=6;per_run=1;elem=F32",
                "index=1;producer=host.1.0.1x1x1x6.0x0x0x1;consumers=tile.0.1;depth=2;elems=6;per_run=1;elem=F32",
                "index=2;producer=tile.0.2;consumers=tile.1.0;depth=2;elems=6;per_run=1;elem=F32",
                "index=3;producer=host.2.0.1x1x1x6.0x0x0x1;consumers=tile.1.1;depth=2;elems=6;per_run=1;elem=F32",
                "index=4;producer=tile.1.2;consumers=host.3.0.1x1x1x6.0x0x0x1;depth=2;elems=6;per_run=1;elem=F32",
            ],
        ),
        needle="tile 0 port 3 is a scratch buffer and takes no FIFO",
    )
    # fifos
    one = "index=0;producer=host.0.0.1x1x1x6.0x0x0x1;consumers=tile.0.0;depth=2;elems=6;per_run=1;elem=F32"
    rest = good_fifos = [
        "index=1;producer=host.1.0.1x1x1x6.0x0x0x1;consumers=tile.0.1;depth=2;elems=6;per_run=1;elem=F32",
        "index=2;producer=tile.0.2;consumers=tile.1.0;depth=2;elems=6;per_run=1;elem=F32",
        "index=3;producer=host.2.0.1x1x1x6.0x0x0x1;consumers=tile.1.1;depth=2;elems=6;per_run=1;elem=F32",
        "index=4;producer=tile.1.2;consumers=host.3.0.1x1x1x6.0x0x0x1;depth=2;elems=6;per_run=1;elem=F32",
    ]
    refused(recipe(fifos=[one.replace("elem=F32", "elem=F16"), *rest]), needle="not an element the core ABI moves")
    refused(recipe(fifos=[one.replace("elems=6", "elems=0"), *rest]), needle="expected an integer >= 1")
    refused(recipe(fifos=[one.replace("depth=2", "depth=two"), *rest]), needle="depth is 'two'")
    refused(recipe(fifos=[one.replace("consumers=tile.0.0", "consumers="), *rest]), needle="has no consumer")
    refused(recipe(fifos=[one.replace("consumers=tile.0.0", "consumers=host.3.0.1x1x1x6.0x0x0x1"), *rest]), needle="host to the host")
    refused(recipe(fifos=[one.replace("host.0", "disk.0"), *rest]), needle="neither host")
    refused(recipe(fifos=[one.replace("host.0", "host.9"), *rest]), needle="host binding 9 does not exist")
    refused(recipe(fifos=[one.replace("host.0", "host.3"), *rest]), needle="contradicting the FIFO's direction")
    refused(recipe(fifos=[one.replace("elems=6", "elems=7"), *rest]), needle="does not move the FIFO's 7")
    # host windows
    refused(recipe(fifos=[one.replace("host.0.0.", "host.0.1."), *rest]), needle="reaches outside host binding 0")
    refused(recipe(fifos=[one.replace("1x1x1x6.0x0x0x1", "1x1x2x3.0x0x6x1"), *rest]), needle="reaches outside host binding 0")
    refused(recipe(fifos=[one.replace("1x1x1x6", "1x1x6"), *rest]), needle="expected four values")
    refused(recipe(fifos=[one.replace("1x1x1x6", "1x1x0x6"), *rest]), needle="expected an integer >= 1")
    refused(recipe(fifos=[one.replace("per_run=1", "per_run=0"), *rest]), needle="expected an integer >= 1")
    refused(recipe(fifos=[one.replace("tile.0.0", "tile.5.0"), *rest]), needle="tile 5 port 0 does not exist")
    refused(recipe(fifos=[one.replace("host.0", "host.1"), *rest]), needle="binding 0 is the host end of no FIFO")
    refused(recipe(fifos=[one.replace("tile.0.0", "tile.0.1"), *rest]), needle="wired by 0 FIFO ends")
    refused(recipe(fifos=[one.replace("consumers=tile.0.0", "consumers=tile.0.0,tile.0.0"), *rest]), needle="wired by 2 FIFO ends")
    # a streamed contraction on two tiles: tile t reads all of A (binding 0, [2, 4]) and its 3 columns of B
    # (binding 1, [4, 6]) in two runs of K, and drains its 3 columns of C (binding 2, [2, 6])
    streamed_fifos = [
        "index=0;producer=host.0.0.1x2x2x2.0x2x4x1;consumers=tile.0.0,tile.1.0;depth=2;elems=4;per_run=2;elem=F32",
        "index=1;producer=host.1.0.1x2x2x3.0x12x6x1;consumers=tile.0.1;depth=2;elems=6;per_run=2;elem=F32",
        "index=2;producer=host.1.3.1x2x2x3.0x12x6x1;consumers=tile.1.1;depth=2;elems=6;per_run=2;elem=F32",
        "index=3;producer=tile.0.2;consumers=host.2.0.1x1x2x3.0x0x6x1;depth=2;elems=6;per_run=1;elem=F32",
        "index=4;producer=tile.1.2;consumers=host.2.3.1x1x2x3.0x0x6x1;depth=2;elems=6;per_run=1;elem=F32",
    ]
    streamed_tiles = ["index=0;ports=0,1,3;steps=2", "index=1;ports=0,2,4;steps=2"]
    streamed_bindings = [
        "index=0;element=F32;access=Read;dims=[2, 4];accessed=8;arena=0;offset=0",
        "index=1;element=F32;access=Read;dims=[4, 6];accessed=24;arena=0;offset=8",
        "index=2;element=F32;access=Write;dims=[2, 6];accessed=12;arena=1;offset=0",
    ]
    streamed_objects = ["tile=0;file=first.o;symbol=f", "tile=1;file=first.o;symbol=f"]
    streamed_carried = ["tile=0;file=carry.o;symbol=c", "tile=1;file=carry.o;symbol=c"]

    def streamed(tiles=streamed_tiles, fifos=streamed_fifos, carried=streamed_carried):
        text = recipe(
            tiles=tiles,
            fifos=fifos,
            arenas=["index=0;access=Read;elem=F32;elements=32", "index=1;access=Write;elem=F32;elements=12"],
            bindings=streamed_bindings,
            objects=streamed_objects,
        )
        return text + "".join(field("carried", c) for c in carried)

    _, _, tiles, fifos, objects = check_recipe(parse_recipe(streamed()), "npu2")
    assert [t["steps"] for t in tiles] == [2, 2] and objects[1]["carried"]["file"] == "carry.o"
    assert fifos[2]["producer"] == ("host", 1, (3, (1, 2, 2, 3), (0, 12, 6, 1)))
    # drop one tile's share of the output: its columns are drained by no window
    short = [f.replace("consumers=host.2.3.1x1x2x3.0x0x6x1", "consumers=tile.9.9") for f in streamed_fifos]
    refused(streamed(fifos=short), needle="tile 9 port 9 does not exist")
    halved = [*streamed_fifos[:4], streamed_fifos[4].replace("elems=6", "elems=3").replace("1x1x2x3", "1x1x1x3")]
    refused(streamed(fifos=halved), needle="written binding 2: its windows drain 9 of 12")
    # both tiles drain the first tile's columns: as many elements as the output holds, half of it never written
    twice = [*streamed_fifos[:4], streamed_fifos[4].replace("host.2.3.", "host.2.0.")]
    refused(streamed(fifos=twice), needle="written binding 2: element 0 is drained twice")
    # one drain whose own loops come back to an element: rows [0, 1, 2] and [2, 3, 4]
    folded = recipe().replace("host.3.0.1x1x1x6.0x0x0x1", "host.3.0.1x1x2x3.0x0x2x1")
    refused(folded, needle="written binding 3: element 2 is drained twice")
    # a result of 2^40 rows drained one column at a time: compared by its loops, not row by row
    rows = 1 << 40

    def columns(second_offset, second_stride):
        drains = [
            f"index={port};producer=tile.0.{port};consumers=host.1.{offset}.1x1x{rows}x1.0x0x{stride}x1;depth=2;elems={rows};per_run=1;elem=F32"
            for port, (offset, stride) in enumerate([(0, 2), (second_offset, second_stride)], start=1)
        ]
        return recipe(
            tiles=["index=0;ports=0,1,2;steps=1"],
            fifos=["index=0;producer=host.0.0.1x1x1x1.0x0x0x1;consumers=tile.0.0;depth=2;elems=1;per_run=1;elem=F32", *drains],
            arenas=["index=0;access=Read;elem=F32;elements=1", f"index=1;access=Write;elem=F32;elements={2 * rows}"],
            bindings=[
                "index=0;element=F32;access=Read;dims=[1];accessed=1;arena=0;offset=0",
                f"index=1;element=F32;access=Write;dims=[{rows}, 2];accessed={2 * rows};arena=1;offset=0",
            ],
            objects=["tile=0;file=first.o;symbol=f"],
        )

    check_recipe(parse_recipe(columns(1, 2)), "npu2")
    refused(columns(0, 2), needle="written binding 1: element 0 is drained twice")
    refused(columns(1, 1), needle="written binding 1: element 2 is drained twice")
    check_overlap_against_listing()
    three = [t.replace("steps=2", "steps=3") for t in streamed_tiles]
    refused(streamed(tiles=three), needle="moves 2 buffers in a program of 3 steps")
    # Streamed written port matching steps is valid (with or without a carried body); mismatched steps is refused.
    streamed_out = [*streamed_fifos[:3], streamed_fifos[3].replace("elems=6;per_run=1", "elems=3;per_run=2"), streamed_fifos[4]]
    check_recipe(parse_recipe(streamed(fifos=streamed_out, carried=[])), "npu2")
    bad_out = [*streamed_fifos[:3], streamed_fifos[3].replace("elems=6;per_run=1", "elems=2;per_run=3"), streamed_fifos[4]]
    refused(streamed(fifos=bad_out), needle="tile 0 port 2 moves 3 buffers")
    # Outer repeat (stride 0 on outermost loop) on a read binding is valid; inner zero stride is refused.
    repeat_read = [
        "index=0;producer=host.0.0.2x1x1x6.0x0x0x1;consumers=tile.0.0;depth=2;elems=6;per_run=2;elem=F32",
        "index=1;producer=tile.0.1;consumers=host.1.0.1x1x1x12.0x0x0x1;depth=2;elems=6;per_run=2;elem=F32",
    ]
    check_recipe(
        parse_recipe(
            recipe(
                tiles=["index=0;ports=0,1;steps=2"],
                fifos=repeat_read,
                arenas=["index=0;access=Read;elem=F32;elements=6", "index=1;access=Write;elem=F32;elements=12"],
                bindings=[
                    "index=0;element=F32;access=Read;dims=[6];accessed=6;arena=0;offset=0",
                    "index=1;element=F32;access=Write;dims=[12];accessed=12;arena=1;offset=0",
                ],
                objects=["tile=0;file=first.o;symbol=f"],
            )
        ),
        "npu2",
    )
    inner_zero = [
        "index=0;producer=host.0.0.1x2x2x3.0x3x0x1;consumers=tile.0.0;depth=2;elems=6;per_run=2;elem=F32",
        "index=1;producer=tile.0.1;consumers=host.1.0.1x1x1x12.0x0x0x1;depth=2;elems=6;per_run=2;elem=F32",
    ]
    refused(
        recipe(
            tiles=["index=0;ports=0,1;steps=2"],
            fifos=inner_zero,
            arenas=["index=0;access=Read;elem=F32;elements=6", "index=1;access=Write;elem=F32;elements=12"],
            bindings=[
                "index=0;element=F32;access=Read;dims=[6];accessed=6;arena=0;offset=0",
                "index=1;element=F32;access=Write;dims=[12];accessed=12;arena=1;offset=0",
            ],
            objects=["tile=0;file=first.o;symbol=f"],
        ),
        needle="zero stride on an inner loop",
    )
    unstreamed = [f.replace("elems=4;per_run=2", "elems=8;per_run=1").replace("elems=6;per_run=2", "elems=12;per_run=1") for f in streamed_fifos]
    refused(streamed(fifos=unstreamed), needle="and no port of it is streamed")
    extra = "index=5;producer=host.0.0.1x2x2x2.0x2x4x1;consumers=tile.1.1;depth=2;elems=4;per_run=2;elem=F32"
    refused(streamed(fifos=[*streamed_fifos, extra]), needle="which the tile wires to another fifo")
    # Multi-step tile without carried body is valid (runs first body every step).
    check_recipe(parse_recipe(streamed(carried=streamed_carried[:1])), "npu2")
    refused(streamed(carried=[*streamed_carried, streamed_carried[0]]), needle="has none to take")
    refused(recipe() + field("carried", "tile=0;file=core-a.o;symbol=s"), needle="tile 0 runs 1 step")
    # Last objects: valid on steps >= 2 (without carried at steps == 2; with or without carried at steps >= 3),
    # refused on steps == 1 and refused with carried on steps == 2.
    _, _, _, _, last_objs = check_recipe(
        parse_recipe(
            streamed(carried=[])
            + field("last", "tile=0;file=last.o;symbol=l")
            + field("last", "tile=1;file=last.o;symbol=l")
        ),
        "npu2",
    )
    assert last_objs[0]["carried"] is None and last_objs[0]["last"]["file"] == "last.o"
    refused(
        streamed() + field("last", "tile=0;file=last.o;symbol=l"),
        needle="tile 0 runs 2 steps with a last object; it takes no carried object",
    )
    refused(
        recipe() + field("last", "tile=0;file=core-a.o;symbol=s"),
        needle="tile 0 runs 1 step; it takes no last object",
    )
    refused(
        streamed(carried=[])
        + field("last", "tile=0;file=last.o;symbol=l")
        + field("last", "tile=0;file=last.o;symbol=l"),
        needle="has none to take",
    )
    three_step_fifos = [
        "index=0;producer=host.0.0.1x3x2x2.0x2x6x1;consumers=tile.0.0;depth=2;elems=4;per_run=3;elem=F32",
        "index=1;producer=tile.0.1;consumers=host.1.0.1x1x1x6.0x0x0x1;depth=2;elems=6;per_run=1;elem=F32",
    ]
    three_step = (
        recipe(
            tiles=["index=0;ports=0,1;steps=3;scratch=6:F32"],
            fifos=three_step_fifos,
            arenas=["index=0;access=Read;elem=F32;elements=12", "index=1;access=Write;elem=F32;elements=6"],
            bindings=[
                "index=0;element=F32;access=Read;dims=[2, 6];accessed=12;arena=0;offset=0",
                "index=1;element=F32;access=Write;dims=[2, 3];accessed=6;arena=1;offset=0",
            ],
            objects=["tile=0;file=first.o;symbol=f"],
        )
        + field("carried", "tile=0;file=carry.o;symbol=c")
        + field("last", "tile=0;file=last.o;symbol=l")
    )
    _, _, _, _, objs3 = check_recipe(parse_recipe(three_step), "npu2")
    assert objs3[0]["first"]["file"] == "first.o"
    assert objs3[0]["carried"]["file"] == "carry.o"
    assert objs3[0]["last"]["file"] == "last.o"
    # BF16, moved as stored: two elements to a transfer unit
    half_bindings = [
        "index=0;element=Bf16;access=Read;dims=[3, 4];accessed=12;arena=0;offset=0",
        "index=1;element=Bf16;access=Write;dims=[3, 4];accessed=12;arena=1;offset=0",
    ]

    def half(window="1x1x1x12.0x0x0x1", elems=12, dims="[3, 4]"):
        return recipe(
            tiles=["index=0;ports=0,1;steps=1"],
            fifos=[
                f"index=0;producer=host.0.0.{window};consumers=tile.0.0;depth=2;elems={elems};per_run=1;elem=Bf16",
                "index=1;producer=tile.0.1;consumers=host.1.0.1x1x1x12.0x0x0x1;depth=2;elems=12;per_run=1;elem=Bf16",
            ],
            arenas=["index=0;access=Read;elem=Bf16;elements=12", "index=1;access=Write;elem=Bf16;elements=12"],
            bindings=[b.replace("[3, 4]", dims, 1) if i == 0 else b for i, b in enumerate(half_bindings)],
            objects=["tile=0;file=core-a.o;symbol=s"],
        )

    arenas, _, _, fifos, _ = check_recipe(parse_recipe(half()), "npu2")
    assert [a["element"] for a in arenas] == ["Bf16", "Bf16"] and ELEMENTS[fifos[0]["element"]] == ("bfloat16", 2)
    check_recipe(parse_recipe(half(window="1x1x2x6.0x0x6x1")), "npu2")
    refused(half(dims="[4, 3]"), needle="innermost extent of 3 Bf16")
    refused(half(dims="[]"), needle="innermost extent of 1 Bf16")
    refused(half(elems=11), needle="buffers of 11 Bf16 elements")
    # rows of an odd length, an outer loop that moves rows an odd stride apart, and a strided innermost loop
    refused(half(window="1x1x4x3.0x0x3x1"), needle="in whole 4-byte transfers")
    refused(half(window="1x1x2x6.0x0x5x1"), needle="in whole 4-byte transfers")
    refused(half(window="1x1x1x12.0x0x0x2"), needle="in whole 4-byte transfers")
    refused(half().replace("host.0.0.", "host.0.1."), needle="in whole 4-byte transfers")
    # arenas and bindings
    arena = ["index=0;access=Read;elem=F32;elements=18", "index=1;access=Write;elem=F32;elements=6"]
    refused(recipe(arenas=["index=1;access=Read;elem=F32;elements=18", arena[1]]), needle="arena 0 is out of order")
    refused(recipe(arenas=["index=0;access=Both;elem=F32;words=18", arena[1]]), needle="unknown access")
    refused(recipe(arenas=["index=0;access=Read;elem=RawBytes;elements=18", arena[1]]), needle="not an element the core ABI moves")
    refused(recipe(arenas=["index=0;access=Read;elem=F32;elements=0", arena[1]]), needle="expected an integer >= 1")
    bound = [
        "index=0;element=F32;access=Read;dims=[2, 3];accessed=6;arena=0;offset=0",
        "index=1;element=F32;access=Read;dims=[2, 3];accessed=6;arena=0;offset=6",
        "index=2;element=F32;access=Read;dims=[2, 3];accessed=6;arena=0;offset=12",
        "index=3;element=F32;access=Write;dims=[2, 3];accessed=6;arena=1;offset=0",
    ]

    def bind(i, text):
        return [text if j == i else b for j, b in enumerate(bound)]

    refused(recipe(bindings=bind(0, bound[0].replace("index=0", "index=1"))), needle="binding 0 is out of order")
    refused(recipe(bindings=bind(0, bound[0].replace("F32", "I32", 1))), needle="does not belong to arena 0")
    refused(recipe(bindings=bind(0, bound[0].replace("Read", "Write"))), needle="does not belong to arena 0")
    refused(recipe(bindings=bind(0, bound[0].replace("arena=0", "arena=7"))), needle="arena 7 does not exist")
    refused(recipe(bindings=bind(2, bound[2].replace("offset=12", "offset=13"))), needle="run past arena 0")
    refused(recipe(bindings=bind(0, bound[0].replace("[2, 3]", "2, 3"))), needle="is not a list")
    refused(recipe(bindings=bind(0, bound[0].replace("[2, 3]", "[2, x]"))), needle="is not an integer")
    refused(recipe(bindings=bind(0, bound[0].replace("accessed=6", "accessed=7"))), needle="exceeds the binding's 6")
    refused(recipe(bindings=bind(0, bound[0].replace("index=0;", ""))), needle="no 'index'")
    # objects
    refused(recipe(objects=["tile=0;file=core-a.o;symbol=poot_seq_binary"]), needle="1 objects for 2 tiles")
    refused(recipe(objects=["tile=1;file=core-a.o;symbol=s", "tile=1;file=core-b.o;symbol=s"]), needle="object 0 is out of order")
    refused(recipe(objects=["tile=0;file=../core-a.o;symbol=s", "tile=1;file=core-b.o;symbol=s"]), needle="not a plain object file name")
    refused(recipe(objects=["tile=0;file=core-a.o;symbol=1bad", "tile=1;file=core-b.o;symbol=s"]), needle="not a C identifier")
    with tempfile.TemporaryDirectory() as empty:
        try:
            check_recipe(parse_recipe(recipe()), "npu2", empty)
        except DriverError as error:
            assert "not in the objects directory" in str(error), str(error)
        else:
            raise AssertionError("accepted a recipe whose object file is missing")
    # Peano states its source revision in full, or the driver states no toolchain
    peano = "clang version 21.0.0 (https://github.com/Xilinx/llvm-aie c9c5ecb725fc8c765e4b687356e6ec1e54da7a0e)"
    assert peano_revision(peano) == "c9c5ecb725fc8c765e4b687356e6ec1e54da7a0e", peano_revision(peano)
    for unstated in ("clang version 21.0.0", peano.replace("c9c5ecb725fc8c765e4b687356e6ec1e54da7a0e", "c9c5ecb7")):
        try:
            peano_revision(unstated)
        except DriverError as error:
            assert "no source revision" in str(error), str(error)
        else:
            raise AssertionError(f"took a revision from {unstated!r}")


def main(argv):
    parser = argparse.ArgumentParser(prog="poot-aie-link", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--platforms", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="exercise the recipe refusals (no toolchain needed)")
    sub = parser.add_subparsers(dest="command")
    link_parser = sub.add_parser("link")
    for name in ("platform", "objects", "recipe", "xclbin", "insts"):
        link_parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    try:
        if args.version:
            print(version_line())
        elif args.self_test:
            self_test()
        elif args.platforms:
            print("\n".join(PLATFORMS))
        elif args.command == "link":
            link(args.platform, args.objects, args.recipe, args.xclbin, args.insts)
        else:
            parser.error("one of --version, --platforms, --self-test or `link` is required")
    except DriverError as error:
        print(f"poot-aie-link: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
