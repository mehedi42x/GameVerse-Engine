#!/usr/bin/env python3
"""Assemble the GameVerse host MVP shaders to SPIR-V and emit shaders.hpp.

Why this exists: the build VM for this increment has no glslangValidator /
glslc, so the two tiny MVP shaders (shaders/mvp.vert, shaders/mvp.frag)
are assembled here instruction by instruction instead of being pasted as
unexplained binary blobs. The GLSL files are the reference source; this
script emits semantically identical SPIR-V 1.0 (Vulkan 1.0) modules.

When a real shader compiler is available, regenerate from the GLSL, e.g.:
    glslangValidator -V shaders/mvp.vert -o mvp.vert.spv
    glslangValidator -V shaders/mvp.frag -o mvp.frag.spv
and replace the word arrays in shaders.hpp. The pipeline layout
(location 0 = vec3 position, location 1 = vec3 colour, push constants
{mat4 mvp; vec4 tint;}) must not change without updating
vulkan_renderer.cpp to match.

Vertex shader ids: 1 void, 2 float, 3 vec3, 4 vec4, 5 mat4,
6 push-constant struct, 7 ptr PushConstant struct, 8 pc,
9 ptr Input vec3, 10 inPosition, 11 inColor, 12 ptr Output vec3,
13 outColor, 14 ptr Output vec4, 15 gl_Position,
16 ptr PushConstant mat4, 17 ptr PushConstant vec4, 18 int32,
19 const 0, 20 const 1, 21 const float 1.0, 22 function type,
23 main, 24 label, 25.. temporaries.
Fragment shader ids: 1 void, 2 float, 3 vec3, 4 vec4,
5 ptr Input vec3, 6 inColor, 7 ptr Output vec4, 8 outColor,
9 const float 1.0, 10 function type, 11 main, 12 label, 13.. temps.
"""

import struct
import sys
from pathlib import Path

# --- SPIR-V opcodes (only the subset used below) -------------------------
OP = {
    "Source": 3, "Name": 5, "MemberName": 6, "Extension": 10,
    "ExtInstImport": 11, "MemoryModel": 14, "EntryPoint": 15,
    "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19,
    "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23,
    "TypeMatrix": 24, "TypePointer": 32, "TypeFunction": 33,
    "Constant": 43, "Function": 54, "FunctionEnd": 56,
    "Variable": 59, "Load": 61, "Store": 62, "AccessChain": 65,
    "TypeStruct": 30, "Decorate": 71, "MemberDecorate": 72, "CompositeConstruct": 80,
    "VectorShuffle": 79, "MatrixTimesVector": 144, "FMul": 133,
    "Label": 248, "Return": 253,
}
CAP_SHADER = 1
ADDR_LOGICAL = 0
MEM_GLSL450 = 1
EXEC_VERTEX, EXEC_FRAGMENT = 0, 4
EXEC_MODE_ORIGIN_UPPER_LEFT = 7
STORAGE_INPUT, STORAGE_OUTPUT, STORAGE_PUSH_CONSTANT = 1, 3, 9
DEC_BLOCK, DEC_BUILTIN, DEC_LOCATION, DEC_OFFSET = 2, 11, 30, 35
BUILTIN_POSITION = 0
FUNC_NONE = 0
SOURCE_GLSL = 2


def inst(name, *operands):
    body = []
    for operand in operands:
        if isinstance(operand, str):
            raw = operand.encode() + b"\x00"
            raw += b"\x00" * (-len(raw) % 4)
            body.extend(struct.unpack("<%dI" % (len(raw) // 4), raw))
        elif isinstance(operand, float):
            body.append(struct.unpack("<I", struct.pack("<f", operand))[0])
        else:
            body.append(operand & 0xFFFFFFFF)
    return [((len(body) + 1) << 16) | OP[name]] + body


def module(body, bound):
    header = [
        0x07230203,          # magic
        0x00010000,          # SPIR-V 1.0
        0,                   # generator (Khronos tool id 0 = unknown)
        bound,               # id bound
        0,                   # schema
    ]
    return header + body


def build_vertex():
    # Id map (final): 1 void, 2 float, 3 vec3, 4 vec4, 5 mat4,
    # 6 pc struct, 7 ptr PushConstant struct, 8 pc var,
    # 9 ptr Input vec3, 10 inPosition, 11 inColor,
    # 12 ptr Output vec3, 13 outColor, 14 ptr Output vec4,
    # 15 gl_Position, 16 ptr PushConstant mat4, 17 ptr PushConstant vec4,
    # 18 int32, 19 const 0, 20 const 1, 21 const float 1.0,
    # 22 function type, 23 main, 24 label, 25.. temporaries.
    w = []
    w += inst("Capability", CAP_SHADER)
    w += inst("MemoryModel", ADDR_LOGICAL, MEM_GLSL450)
    w += inst("EntryPoint", EXEC_VERTEX, 23, "main", 10, 11, 13, 15)
    w += inst("Source", SOURCE_GLSL, 450)
    w += inst("Name", 23, "main")
    w += inst("Name", 10, "inPosition")
    w += inst("Name", 11, "inColor")
    w += inst("Name", 13, "outColor")
    w += inst("Name", 8, "pc")
    w += inst("MemberName", 6, 0, "mvp")
    w += inst("MemberName", 6, 1, "tint")
    w += inst("Decorate", 10, DEC_LOCATION, 0)
    w += inst("Decorate", 11, DEC_LOCATION, 1)
    w += inst("Decorate", 13, DEC_LOCATION, 0)
    w += inst("Decorate", 15, DEC_BUILTIN, BUILTIN_POSITION)
    w += inst("Decorate", 6, DEC_BLOCK)
    w += inst("MemberDecorate", 6, 0, DEC_OFFSET, 0)
    w += inst("MemberDecorate", 6, 1, DEC_OFFSET, 64)
    # Types and constants.
    w += inst("TypeVoid", 1)
    w += inst("TypeFloat", 2, 32)
    w += inst("TypeVector", 3, 2, 3)          # vec3
    w += inst("TypeVector", 4, 2, 4)          # vec4
    w += inst("TypeMatrix", 5, 4, 4)          # mat4 (columns of vec4)
    w += inst("TypeStruct", 6, 5, 4)          # {mat4 mvp; vec4 tint;}
    w += inst("TypePointer", 7, STORAGE_PUSH_CONSTANT, 6)
    w += inst("TypePointer", 9, STORAGE_INPUT, 3)
    w += inst("TypePointer", 12, STORAGE_OUTPUT, 3)
    w += inst("TypePointer", 14, STORAGE_OUTPUT, 4)
    w += inst("TypePointer", 16, STORAGE_PUSH_CONSTANT, 5)
    w += inst("TypePointer", 17, STORAGE_PUSH_CONSTANT, 4)
    w += inst("TypeInt", 18, 32, 1)
    w += inst("Constant", 18, 19, 0)
    w += inst("Constant", 18, 20, 1)
    w += inst("Constant", 2, 21, 1.0)
    w += inst("TypeFunction", 22, 1)
    # Variables.
    w += inst("Variable", 7, 8, STORAGE_PUSH_CONSTANT)
    w += inst("Variable", 9, 10, STORAGE_INPUT)
    w += inst("Variable", 9, 11, STORAGE_INPUT)
    w += inst("Variable", 12, 13, STORAGE_OUTPUT)
    w += inst("Variable", 14, 15, STORAGE_OUTPUT)
    # main()
    w += inst("Function", 1, 23, FUNC_NONE, 22)
    w += inst("Label", 24)
    w += inst("AccessChain", 16, 25, 8, 19)       # &pc.mvp
    w += inst("Load", 5, 26, 25)                  # mvp
    w += inst("Load", 3, 27, 10)                  # inPosition
    w += inst("CompositeConstruct", 4, 28, 27, 21)  # vec4(pos, 1.0)
    w += inst("MatrixTimesVector", 4, 29, 26, 28)
    w += inst("Store", 15, 29)                    # gl_Position
    w += inst("AccessChain", 17, 30, 8, 20)       # &pc.tint
    w += inst("Load", 4, 31, 30)                  # tint
    w += inst("VectorShuffle", 3, 32, 31, 31, 0, 1, 2)  # tint.rgb
    w += inst("Load", 3, 33, 11)                  # inColor
    w += inst("FMul", 3, 34, 33, 32)
    w += inst("Store", 13, 34)                    # outColor
    w += inst("Return")
    w += inst("FunctionEnd")
    return module(w, bound=35)


def build_fragment():
    # Id map: 1 void, 2 float, 3 vec3, 4 vec4, 5 ptr Input vec3,
    # 6 inColor, 7 ptr Output vec4, 8 outColor, 9 const float 1.0,
    # 10 function type, 11 main, 12 label, 13.. temporaries.
    w = []
    w += inst("Capability", CAP_SHADER)
    w += inst("MemoryModel", ADDR_LOGICAL, MEM_GLSL450)
    w += inst("EntryPoint", EXEC_FRAGMENT, 11, "main", 6, 8)
    w += inst("ExecutionMode", 11, EXEC_MODE_ORIGIN_UPPER_LEFT)
    w += inst("Source", SOURCE_GLSL, 450)
    w += inst("Name", 11, "main")
    w += inst("Name", 6, "inColor")
    w += inst("Name", 8, "outColor")
    w += inst("Decorate", 6, DEC_LOCATION, 0)
    w += inst("Decorate", 8, DEC_LOCATION, 0)
    w += inst("TypeVoid", 1)
    w += inst("TypeFloat", 2, 32)
    w += inst("TypeVector", 3, 2, 3)
    w += inst("TypeVector", 4, 2, 4)
    w += inst("TypePointer", 5, STORAGE_INPUT, 3)
    w += inst("TypePointer", 7, STORAGE_OUTPUT, 4)
    w += inst("Constant", 2, 9, 1.0)
    w += inst("TypeFunction", 10, 1)
    w += inst("Variable", 5, 6, STORAGE_INPUT)
    w += inst("Variable", 7, 8, STORAGE_OUTPUT)
    w += inst("Function", 1, 11, FUNC_NONE, 10)
    w += inst("Label", 12)
    w += inst("Load", 3, 13, 6)                    # inColor
    w += inst("CompositeConstruct", 4, 14, 13, 9)  # vec4(rgb, 1.0)
    w += inst("Store", 8, 14)
    w += inst("Return")
    w += inst("FunctionEnd")
    return module(w, bound=15)


def check(words, label):
    assert words[0] == 0x07230203, label
    assert words[1] == 0x00010000, label
    bound = words[3]
    i = 5
    seen_entry = False
    while i < len(words):
        wc = words[i] >> 16
        opcode = words[i] & 0xFFFF
        assert wc >= 1 and i + wc <= len(words), (label, i, wc)
        if opcode == OP["EntryPoint"]:
            seen_entry = True
        i += wc
    assert i == len(words), label
    assert seen_entry, label
    # Every id-looking operand is < bound is too strict to check blindly
    # (literals/offsets share the space); bound sanity only.
    assert bound > 10, label
    print(f"{label}: {len(words)} words, bound {bound}, ok")


def emit(words, name):
    lines = [f"inline constexpr std::uint32_t {name}[] = {{"]
    for i in range(0, len(words), 6):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i + 6])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main():
    vert = build_vertex()
    frag = build_fragment()
    check(vert, "mvp.vert")
    check(frag, "mvp.frag")
    out = Path(__file__).resolve().parent.parent / "shaders.hpp"
    out.write_text(
        "#pragma once\n"
        "// GENERATED by tools/build_shaders.py -- do not edit by hand.\n"
        "// SPIR-V 1.0 for shaders/mvp.vert and shaders/mvp.frag\n"
        "// (location 0 = vec3 position, location 1 = vec3 colour,\n"
        "// push constants {mat4 mvp; vec4 tint;}). Regenerate from the\n"
        "// GLSL with glslangValidator when available; see the script.\n"
        "#include <cstdint>\n\n"
        "namespace gv::host {\n\n"
        + emit(vert, "kMvpVertexSpirv") + "\n\n"
        + emit(frag, "kMvpFragmentSpirv") + "\n\n"
        "}  // namespace gv::host\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
