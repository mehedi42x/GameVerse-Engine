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
    "TypeMatrix": 24, "TypeImage": 25, "TypeSampler": 26,
    "TypeSampledImage": 27, "TypeArray": 28, "TypeStruct": 30,
    "TypePointer": 32, "TypeFunction": 33, "Constant": 43,
    "ConstantComposite": 44, "Function": 54, "FunctionEnd": 56,
    "Variable": 59, "Load": 61, "Store": 62, "AccessChain": 65,
    "Decorate": 71, "MemberDecorate": 72, "VectorShuffle": 79,
    "CompositeConstruct": 80, "CompositeExtract": 81,
    "SampledImage": 86, "ImageSampleImplicitLod": 87,
    "FNegate": 127, "FAdd": 129, "FSub": 131, "FMul": 133,
    "VectorTimesScalar": 142, "MatrixTimesScalar": 143,
    "MatrixTimesVector": 144, "Dot": 148, "Select": 169,
    "FOrdGreaterThan": 180, "Label": 248, "Return": 253,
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
    # Matrix members of a Block struct must carry ColMajor +
    # MatrixStride (column stride = 16 B for vec4 columns); glslang
    # always emits both, strict drivers may reject the module without.
    w += inst("MemberDecorate", 6, 0, 5)        # ColMajor
    w += inst("MemberDecorate", 6, 0, 7, 16)    # MatrixStride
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
    matrix_types = set()
    while i < len(words):
        wc = words[i] >> 16
        opcode = words[i] & 0xFFFF
        assert wc >= 1 and i + wc <= len(words), (label, i, wc)
        operands = words[i + 1:i + wc]
        if opcode == OP["EntryPoint"]:
            seen_entry = True
        if opcode == OP["TypeMatrix"]:
            matrix_types.add(operands[0])
        # GLSLShared(8)/GLSLPacked(9)/CPacked(10) decorations are not
        # valid in Vulkan SPIR-V (ColMajor is 5, RowMajor is 4).
        if opcode == OP["Decorate"]:
            assert operands[1] not in (8, 9, 10), (label, i, operands)
        if opcode == OP["MemberDecorate"]:
            assert operands[2] not in (8, 9, 10), (label, i, operands)
            # MatrixStride (7) is column stride: 16 for vec4 columns.
            # 64 (whole mat4) inflates the block past its descriptor
            # range and can crash strict drivers at pipeline creation.
            if operands[2] == 7:
                assert operands[3] == 16, (label, i, operands)
        # OpFAdd/OpFSub/OpFMul result type must be scalar/vector,
        # never a matrix type.
        if opcode in (OP["FAdd"], OP["FSub"], OP["FMul"]):
            assert operands[0] not in matrix_types, (label, i, operands)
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


class Builder:
    """Tiny SPIR-V builder with automatic id allocation (scene /
    skinned shaders; the MVP shaders above use fixed ids)."""

    def __init__(self):
        self.words = []
        self.next_id = 1

    def id(self):
        i = self.next_id
        self.next_id += 1
        return i

    def emit(self, name, *operands):
        self.words += inst(name, *operands)

    def finish(self):
        return module(self.words, bound=self.next_id)


# Storage classes / decorations beyond the MVP set.
STORAGE_UNIFORM_CONSTANT, STORAGE_UNIFORM = 0, 2
# SPIR-V Decoration enum: ColMajor=5 (9 is GLSLPacked, invalid in Vulkan).
DEC_ARRAY_STRIDE, DEC_MATRIX_STRIDE, DEC_COL_MAJOR = 6, 7, 5
DEC_BINDING, DEC_DESCRIPTOR_SET = 33, 34


def _push_constant_type(b):
    """Push struct {mat4 mvp; vec4 fogColor; vec4 camPos; vec4 params;}
    Returns (struct_id, ptr_id, var_id, ptr_mat4, ptr_vec4)."""
    mat4 = b.id(); vec4 = b.id()
    # ids are emitted by caller-ordered type section; see builders.
    return mat4, vec4


def build_scene_vertex():
    b = Builder()
    void, flt, vec2, vec3, vec4, mat4 = (b.id() for _ in range(6))
    pc_struct, pc_ptr, pc = b.id(), b.id(), b.id()
    in_vec3_ptr, in_pos, in_nrm = b.id(), b.id(), b.id()
    in_vec2_ptr, in_uv = b.id(), b.id()
    in_vec4_ptr, in_col = b.id(), b.id()
    out_vec4_ptr, v_color = b.id(), b.id()
    out_vec2_ptr, v_uv = b.id(), b.id()
    out_vec3_ptr, v_normal, v_fog_color = b.id(), b.id(), b.id()
    out_flt_ptr, v_fog = b.id(), b.id()
    out_pos_ptr, gl_pos = b.id(), b.id()
    pc_mat4_ptr, pc_vec4_ptr = b.id(), b.id()
    i32, c0, c1, c2, c3, f_one = (b.id() for _ in range(6))
    bool_t, func_t, main_fn, label = b.id(), b.id(), b.id(), b.id()

    b.emit("Capability", CAP_SHADER)
    b.emit("MemoryModel", ADDR_LOGICAL, MEM_GLSL450)
    b.emit("EntryPoint", EXEC_VERTEX, main_fn, "main", in_pos, in_nrm,
           in_uv, in_col, v_color, v_uv, v_normal, v_fog, v_fog_color,
           gl_pos)
    b.emit("Source", SOURCE_GLSL, 450)
    for name, i in [("main", main_fn), ("inPosition", in_pos),
                    ("inNormal", in_nrm), ("inUv", in_uv),
                    ("inColor", in_col), ("pc", pc)]:
        b.emit("Name", i, name)
    for member, name in enumerate(["mvp", "fogColor", "camPos", "params"]):
        b.emit("MemberName", pc_struct, member, name)
    for var, loc in [(in_pos, 0), (in_nrm, 1), (in_uv, 2), (in_col, 3),
                     (v_color, 0), (v_uv, 1), (v_normal, 2), (v_fog, 3),
                     (v_fog_color, 4)]:
        b.emit("Decorate", var, DEC_LOCATION, loc)
    b.emit("Decorate", gl_pos, DEC_BUILTIN, BUILTIN_POSITION)
    b.emit("Decorate", pc_struct, DEC_BLOCK)
    for member, off in enumerate([0, 64, 80, 96]):
        b.emit("MemberDecorate", pc_struct, member, DEC_OFFSET, off)
    b.emit("MemberDecorate", pc_struct, 0, DEC_COL_MAJOR)
    b.emit("MemberDecorate", pc_struct, 0, DEC_MATRIX_STRIDE, 16)

    b.emit("TypeVoid", void)
    b.emit("TypeBool", bool_t)
    b.emit("TypeFloat", flt, 32)
    b.emit("TypeVector", vec2, flt, 2)
    b.emit("TypeVector", vec3, flt, 3)
    b.emit("TypeVector", vec4, flt, 4)
    b.emit("TypeMatrix", mat4, vec4, 4)
    b.emit("TypeStruct", pc_struct, mat4, vec4, vec4, vec4)
    b.emit("TypePointer", pc_ptr, STORAGE_PUSH_CONSTANT, pc_struct)
    b.emit("TypePointer", in_vec3_ptr, STORAGE_INPUT, vec3)
    b.emit("TypePointer", in_vec2_ptr, STORAGE_INPUT, vec2)
    b.emit("TypePointer", in_vec4_ptr, STORAGE_INPUT, vec4)
    b.emit("TypePointer", out_vec4_ptr, STORAGE_OUTPUT, vec4)
    b.emit("TypePointer", out_vec2_ptr, STORAGE_OUTPUT, vec2)
    b.emit("TypePointer", out_vec3_ptr, STORAGE_OUTPUT, vec3)
    b.emit("TypePointer", out_flt_ptr, STORAGE_OUTPUT, flt)
    b.emit("TypePointer", pc_mat4_ptr, STORAGE_PUSH_CONSTANT, mat4)
    b.emit("TypePointer", pc_vec4_ptr, STORAGE_PUSH_CONSTANT, vec4)
    b.emit("TypeInt", i32, 32, 1)
    for cid, val in [(c0, 0), (c1, 1), (c2, 2), (c3, 3)]:
        b.emit("Constant", i32, cid, val)
    b.emit("Constant", flt, f_one, 1.0)
    b.emit("TypeFunction", func_t, void)
    b.emit("Variable", pc_ptr, pc, STORAGE_PUSH_CONSTANT)
    b.emit("Variable", in_vec3_ptr, in_pos, STORAGE_INPUT)
    b.emit("Variable", in_vec3_ptr, in_nrm, STORAGE_INPUT)
    b.emit("Variable", in_vec2_ptr, in_uv, STORAGE_INPUT)
    b.emit("Variable", in_vec4_ptr, in_col, STORAGE_INPUT)
    b.emit("Variable", out_vec4_ptr, v_color, STORAGE_OUTPUT)
    b.emit("Variable", out_vec2_ptr, v_uv, STORAGE_OUTPUT)
    b.emit("Variable", out_vec3_ptr, v_normal, STORAGE_OUTPUT)
    b.emit("Variable", out_flt_ptr, v_fog, STORAGE_OUTPUT)
    b.emit("Variable", out_vec3_ptr, v_fog_color, STORAGE_OUTPUT)
    b.emit("Variable", out_vec4_ptr, gl_pos, STORAGE_OUTPUT)

    b.emit("Function", void, main_fn, FUNC_NONE, func_t)
    b.emit("Label", label)
    def load(ty, ptr):
        r = b.id(); b.emit("Load", ty, r, ptr); return r
    def pc_member(member, ptr_ty):
        r = b.id()
        b.emit("AccessChain", ptr_ty, r, pc, [c0, c1, c2, c3][member])
        return r
    mvp = load(mat4, pc_member(0, pc_mat4_ptr))
    pos = load(vec3, in_pos)
    pos4 = b.id()
    b.emit("CompositeConstruct", vec4, pos4, pos, f_one)
    clip = b.id()
    b.emit("MatrixTimesVector", vec4, clip, mvp, pos4)
    b.emit("Store", gl_pos, clip)
    b.emit("Store", v_color, load(vec4, in_col))
    b.emit("Store", v_uv, load(vec2, in_uv))
    b.emit("Store", v_normal, load(vec3, in_nrm))
    fog_color = load(vec4, pc_member(1, pc_vec4_ptr))
    fog_rgb = b.id()
    b.emit("VectorShuffle", vec3, fog_rgb, fog_color, fog_color, 0, 1, 2)
    b.emit("Store", v_fog_color, fog_rgb)
    cam = load(vec4, pc_member(2, pc_vec4_ptr))
    cam_xyz = b.id()
    b.emit("VectorShuffle", vec3, cam_xyz, cam, cam, 0, 1, 2)
    d = b.id()
    b.emit("FSub", vec3, d, pos, cam_xyz)
    dist2 = b.id()
    b.emit("Dot", flt, dist2, d, d)
    params = load(vec4, pc_member(3, pc_vec4_ptr))
    density = b.id()
    b.emit("CompositeExtract", flt, density, params, 0)
    f = b.id()
    b.emit("FMul", flt, f, dist2, density)
    over = b.id()
    b.emit("FOrdGreaterThan", bool_t, over, f, f_one)
    fog = b.id()
    b.emit("Select", flt, fog, over, f_one, f)
    b.emit("Store", v_fog, fog)
    b.emit("Return")
    b.emit("FunctionEnd")
    return b.finish()


def build_skinned_vertex():
    b = Builder()
    void, flt, vec2, vec3, vec4, mat4 = (b.id() for _ in range(6))
    u32, uvec4 = b.id(), b.id()
    pc_struct, pc_ptr, pc = b.id(), b.id(), b.id()
    bones_arr, bones_struct, bones_ptr, u_bones = (b.id() for _ in range(4))
    in_vec3_ptr, in_pos, in_nrm = b.id(), b.id(), b.id()
    in_vec2_ptr, in_uv = b.id(), b.id()
    in_uvec4_ptr, in_joints = b.id(), b.id()
    in_vec4_ptr, in_weights = b.id(), b.id()
    out_vec4_ptr, v_color = b.id(), b.id()
    out_vec2_ptr, v_uv = b.id(), b.id()
    out_vec3_ptr, v_normal, v_fog_color = b.id(), b.id(), b.id()
    out_flt_ptr, v_fog = b.id(), b.id()
    gl_pos = b.id()
    pc_mat4_ptr, pc_vec4_ptr, uni_mat4_ptr = b.id(), b.id(), b.id()
    i32, c0, c1, c2, c3, c64 = (b.id() for _ in range(6))
    f_zero, f_one = b.id(), b.id()
    func_t, main_fn, label = b.id(), b.id(), b.id()

    b.emit("Capability", CAP_SHADER)
    b.emit("MemoryModel", ADDR_LOGICAL, MEM_GLSL450)
    b.emit("EntryPoint", EXEC_VERTEX, main_fn, "main", in_pos, in_nrm,
           in_uv, in_joints, in_weights, v_color, v_uv, v_normal, v_fog,
           v_fog_color, gl_pos)
    b.emit("Source", SOURCE_GLSL, 450)
    for name, i in [("main", main_fn), ("inPosition", in_pos),
                    ("inJoints", in_joints), ("inWeights", in_weights),
                    ("uBones", u_bones), ("pc", pc)]:
        b.emit("Name", i, name)
    b.emit("MemberName", bones_struct, 0, "bones")
    for member, name in enumerate(["mvp", "fogColor", "camPos", "params"]):
        b.emit("MemberName", pc_struct, member, name)
    for var, loc in [(in_pos, 0), (in_nrm, 1), (in_uv, 2),
                     (in_joints, 3), (in_weights, 4), (v_color, 0),
                     (v_uv, 1), (v_normal, 2), (v_fog, 3),
                     (v_fog_color, 4)]:
        b.emit("Decorate", var, DEC_LOCATION, loc)
    b.emit("Decorate", gl_pos, DEC_BUILTIN, BUILTIN_POSITION)
    b.emit("Decorate", u_bones, DEC_DESCRIPTOR_SET, 0)
    b.emit("Decorate", u_bones, DEC_BINDING, 1)
    b.emit("Decorate", bones_arr, DEC_ARRAY_STRIDE, 64)
    b.emit("Decorate", bones_struct, DEC_BLOCK)
    b.emit("MemberDecorate", bones_struct, 0, DEC_OFFSET, 0)
    # MatrixStride is the stride between matrix COLUMNS (16 B for
    # vec4 columns), not the whole mat4. 64 made the shader-side
    # bones block 63*64+3*64+16 bytes -- larger than the 4096 B
    # descriptor range -- which strict drivers (Mali) can crash on
    # at pipeline creation. ArrayStride (64) is the per-element one.
    b.emit("MemberDecorate", bones_struct, 0, DEC_MATRIX_STRIDE, 16)
    b.emit("MemberDecorate", bones_struct, 0, DEC_COL_MAJOR)
    b.emit("Decorate", pc_struct, DEC_BLOCK)
    for member, off in enumerate([0, 64, 80, 96]):
        b.emit("MemberDecorate", pc_struct, member, DEC_OFFSET, off)
    b.emit("MemberDecorate", pc_struct, 0, DEC_COL_MAJOR)
    b.emit("MemberDecorate", pc_struct, 0, DEC_MATRIX_STRIDE, 16)

    b.emit("TypeVoid", void)
    b.emit("TypeFloat", flt, 32)
    b.emit("TypeInt", u32, 32, 0)
    b.emit("TypeVector", vec2, flt, 2)
    b.emit("TypeVector", vec3, flt, 3)
    b.emit("TypeVector", vec4, flt, 4)
    b.emit("TypeVector", uvec4, u32, 4)
    b.emit("TypeMatrix", mat4, vec4, 4)
    b.emit("TypeInt", i32, 32, 1)
    for cid, val in [(c0, 0), (c1, 1), (c2, 2), (c3, 3), (c64, 64)]:
        b.emit("Constant", i32, cid, val)
    b.emit("Constant", flt, f_zero, 0.0)
    b.emit("Constant", flt, f_one, 1.0)
    b.emit("TypeArray", bones_arr, mat4, c64)
    b.emit("TypeStruct", bones_struct, bones_arr)
    b.emit("TypePointer", bones_ptr, STORAGE_UNIFORM, bones_struct)
    b.emit("TypeStruct", pc_struct, mat4, vec4, vec4, vec4)
    b.emit("TypePointer", pc_ptr, STORAGE_PUSH_CONSTANT, pc_struct)
    b.emit("TypePointer", in_vec3_ptr, STORAGE_INPUT, vec3)
    b.emit("TypePointer", in_vec2_ptr, STORAGE_INPUT, vec2)
    b.emit("TypePointer", in_uvec4_ptr, STORAGE_INPUT, uvec4)
    b.emit("TypePointer", in_vec4_ptr, STORAGE_INPUT, vec4)
    b.emit("TypePointer", out_vec4_ptr, STORAGE_OUTPUT, vec4)
    b.emit("TypePointer", out_vec2_ptr, STORAGE_OUTPUT, vec2)
    b.emit("TypePointer", out_vec3_ptr, STORAGE_OUTPUT, vec3)
    b.emit("TypePointer", out_flt_ptr, STORAGE_OUTPUT, flt)
    b.emit("TypePointer", pc_mat4_ptr, STORAGE_PUSH_CONSTANT, mat4)
    b.emit("TypePointer", pc_vec4_ptr, STORAGE_PUSH_CONSTANT, vec4)
    b.emit("TypePointer", uni_mat4_ptr, STORAGE_UNIFORM, mat4)
    b.emit("TypeFunction", func_t, void)
    b.emit("Variable", bones_ptr, u_bones, STORAGE_UNIFORM)
    b.emit("Variable", pc_ptr, pc, STORAGE_PUSH_CONSTANT)
    b.emit("Variable", in_vec3_ptr, in_pos, STORAGE_INPUT)
    b.emit("Variable", in_vec3_ptr, in_nrm, STORAGE_INPUT)
    b.emit("Variable", in_vec2_ptr, in_uv, STORAGE_INPUT)
    b.emit("Variable", in_uvec4_ptr, in_joints, STORAGE_INPUT)
    b.emit("Variable", in_vec4_ptr, in_weights, STORAGE_INPUT)
    b.emit("Variable", out_vec4_ptr, v_color, STORAGE_OUTPUT)
    b.emit("Variable", out_vec2_ptr, v_uv, STORAGE_OUTPUT)
    b.emit("Variable", out_vec3_ptr, v_normal, STORAGE_OUTPUT)
    b.emit("Variable", out_flt_ptr, v_fog, STORAGE_OUTPUT)
    b.emit("Variable", out_vec3_ptr, v_fog_color, STORAGE_OUTPUT)
    b.emit("Variable", out_vec4_ptr, gl_pos, STORAGE_OUTPUT)

    b.emit("Function", void, main_fn, FUNC_NONE, func_t)
    b.emit("Label", label)
    def load(ty, ptr):
        r = b.id(); b.emit("Load", ty, r, ptr); return r
    def extract(ty, composite, index):
        r = b.id()
        b.emit("CompositeExtract", ty, r, composite, index)
        return r
    joints = load(uvec4, in_joints)
    weights = load(vec4, in_weights)
    # OpFAdd is only valid on scalar/vector types in SPIR-V, so the
    # weighted bone sum accumulates per matrix column (vec4) and is
    # reassembled with CompositeConstruct -- exactly what glslang
    # emits for GLSL mat4 + mat4. (Matrix FAdd is invalid SPIR-V and
    # can crash strict drivers, e.g. Mali, at pipeline creation.)
    skin_cols = None
    for k in range(4):
        joint = extract(u32, joints, k)
        weight = extract(flt, weights, k)
        bone_ptr = b.id()
        b.emit("AccessChain", uni_mat4_ptr, bone_ptr, u_bones, c0, joint)
        bone = load(mat4, bone_ptr)
        scaled = b.id()
        b.emit("MatrixTimesScalar", mat4, scaled, bone, weight)
        cols = [extract(vec4, scaled, c) for c in range(4)]
        if skin_cols is None:
            skin_cols = cols
        else:
            acc_cols = []
            for c in range(4):
                acc = b.id()
                b.emit("FAdd", vec4, acc, skin_cols[c], cols[c])
                acc_cols.append(acc)
            skin_cols = acc_cols
    skin = b.id()
    b.emit("CompositeConstruct", mat4, skin, *skin_cols)
    def pc_member(member, ptr_ty):
        r = b.id()
        b.emit("AccessChain", ptr_ty, r, pc, [c0, c1, c2, c3][member])
        return r
    mvp = load(mat4, pc_member(0, pc_mat4_ptr))
    pos = load(vec3, in_pos)
    pos4 = b.id()
    b.emit("CompositeConstruct", vec4, pos4, pos, f_one)
    skinned = b.id()
    b.emit("MatrixTimesVector", vec4, skinned, skin, pos4)
    clip = b.id()
    b.emit("MatrixTimesVector", vec4, clip, mvp, skinned)
    b.emit("Store", gl_pos, clip)
    nrm = load(vec3, in_nrm)
    nrm4 = b.id()
    b.emit("CompositeConstruct", vec4, nrm4, nrm, f_zero)
    sn4 = b.id()
    b.emit("MatrixTimesVector", vec4, sn4, skin, nrm4)
    sn = b.id()
    b.emit("VectorShuffle", vec3, sn, sn4, sn4, 0, 1, 2)
    params = load(vec4, pc_member(3, pc_vec4_ptr))
    cos_yaw = extract(flt, params, 1)
    sin_yaw = extract(flt, params, 2)
    nx, ny, nz = (extract(flt, sn, k) for k in range(3))
    t1, t2 = b.id(), b.id()
    b.emit("FMul", flt, t1, nx, cos_yaw)
    b.emit("FMul", flt, t2, nz, sin_yaw)
    wx = b.id(); b.emit("FAdd", flt, wx, t1, t2)
    t3, t4 = b.id(), b.id()
    b.emit("FMul", flt, t3, nx, sin_yaw)
    b.emit("FMul", flt, t4, nz, cos_yaw)
    wz = b.id(); b.emit("FSub", flt, wz, t4, t3)
    world_n = b.id()
    b.emit("CompositeConstruct", vec3, world_n, wx, ny, wz)
    b.emit("Store", v_normal, world_n)
    white = b.id()
    b.emit("CompositeConstruct", vec4, white, f_one, f_one, f_one, f_one)
    b.emit("Store", v_color, white)
    b.emit("Store", v_uv, load(vec2, in_uv))
    fog_color = load(vec4, pc_member(1, pc_vec4_ptr))
    fog_rgb = b.id()
    b.emit("VectorShuffle", vec3, fog_rgb, fog_color, fog_color, 0, 1, 2)
    b.emit("Store", v_fog_color, fog_rgb)
    b.emit("Store", v_fog, extract(flt, params, 3))
    b.emit("Return")
    b.emit("FunctionEnd")
    return b.finish()


def build_scene_fragment():
    b = Builder()
    void, flt, vec2, vec3, vec4 = (b.id() for _ in range(5))
    bool_t = b.id()
    image_t, sampler_t, sampled_t = b.id(), b.id(), b.id()
    tex_ptr, u_tex = b.id(), b.id()
    in_vec4_ptr, v_color = b.id(), b.id()
    in_vec2_ptr, v_uv = b.id(), b.id()
    in_vec3_ptr, v_normal, v_fog_color = b.id(), b.id(), b.id()
    in_flt_ptr, v_fog = b.id(), b.id()
    out_vec4_ptr, out_color = b.id(), b.id()
    f_zero, f_one, f_amb, f_diff = (b.id() for _ in range(4))
    lx, ly, lz, light_dir = (b.id() for _ in range(4))
    func_t, main_fn, label = b.id(), b.id(), b.id()

    b.emit("Capability", CAP_SHADER)
    b.emit("MemoryModel", ADDR_LOGICAL, MEM_GLSL450)
    b.emit("EntryPoint", EXEC_FRAGMENT, main_fn, "main", v_color, v_uv,
           v_normal, v_fog, v_fog_color, out_color)
    b.emit("ExecutionMode", main_fn, EXEC_MODE_ORIGIN_UPPER_LEFT)
    b.emit("Source", SOURCE_GLSL, 450)
    for name, i in [("main", main_fn), ("uTexture", u_tex),
                    ("outColor", out_color)]:
        b.emit("Name", i, name)
    for var, loc in [(v_color, 0), (v_uv, 1), (v_normal, 2), (v_fog, 3),
                     (v_fog_color, 4), (out_color, 0)]:
        b.emit("Decorate", var, DEC_LOCATION, loc)
    b.emit("Decorate", u_tex, DEC_DESCRIPTOR_SET, 0)
    b.emit("Decorate", u_tex, DEC_BINDING, 0)

    b.emit("TypeVoid", void)
    b.emit("TypeBool", bool_t)
    b.emit("TypeFloat", flt, 32)
    b.emit("TypeVector", vec2, flt, 2)
    b.emit("TypeVector", vec3, flt, 3)
    b.emit("TypeVector", vec4, flt, 4)
    # TypeImage: sampled float, Dim=1 (2D), Depth=0, Arrayed=0, MS=0,
    # Sampled=1, ImageFormat=0 (Unknown).
    b.emit("TypeImage", image_t, flt, 1, 0, 0, 0, 1, 0)
    b.emit("TypeSampler", sampler_t)
    b.emit("TypeSampledImage", sampled_t, image_t)
    b.emit("TypePointer", tex_ptr, STORAGE_UNIFORM_CONSTANT, sampled_t)
    b.emit("TypePointer", in_vec4_ptr, STORAGE_INPUT, vec4)
    b.emit("TypePointer", in_vec2_ptr, STORAGE_INPUT, vec2)
    b.emit("TypePointer", in_vec3_ptr, STORAGE_INPUT, vec3)
    b.emit("TypePointer", in_flt_ptr, STORAGE_INPUT, flt)
    b.emit("TypePointer", out_vec4_ptr, STORAGE_OUTPUT, vec4)
    b.emit("Constant", flt, f_zero, 0.0)
    b.emit("Constant", flt, f_one, 1.0)
    b.emit("Constant", flt, f_amb, 0.55)
    b.emit("Constant", flt, f_diff, 0.45)
    b.emit("Constant", flt, lx, 0.421)
    b.emit("Constant", flt, ly, 0.842)
    b.emit("Constant", flt, lz, 0.337)
    b.emit("ConstantComposite", vec3, light_dir, lx, ly, lz)
    b.emit("TypeFunction", func_t, void)
    b.emit("Variable", tex_ptr, u_tex, STORAGE_UNIFORM_CONSTANT)
    b.emit("Variable", in_vec4_ptr, v_color, STORAGE_INPUT)
    b.emit("Variable", in_vec2_ptr, v_uv, STORAGE_INPUT)
    b.emit("Variable", in_vec3_ptr, v_normal, STORAGE_INPUT)
    b.emit("Variable", in_flt_ptr, v_fog, STORAGE_INPUT)
    b.emit("Variable", in_vec3_ptr, v_fog_color, STORAGE_INPUT)
    b.emit("Variable", out_vec4_ptr, out_color, STORAGE_OUTPUT)

    b.emit("Function", void, main_fn, FUNC_NONE, func_t)
    b.emit("Label", label)
    def load(ty, ptr):
        r = b.id(); b.emit("Load", ty, r, ptr); return r
    sampled = b.id()
    # OpSampledImage takes the image and sampler separately; a
    # combined image-sampler variable loads as OpTypeSampledImage
    # directly in SPIR-V for Vulkan (glslang emits OpLoad of the
    # sampled-image type). Load it and sample.
    tex_var = load(sampled_t, u_tex)
    uv = load(vec2, v_uv)
    tex = b.id()
    b.emit("ImageSampleImplicitLod", vec4, tex, tex_var, uv)
    nrm = load(vec3, v_normal)
    ndl = b.id()
    b.emit("Dot", flt, ndl, nrm, light_dir)
    pos = b.id()
    b.emit("FOrdGreaterThan", bool_t, pos, ndl, f_zero)
    clamped = b.id()
    b.emit("Select", flt, clamped, pos, ndl, f_zero)
    diff = b.id()
    b.emit("FMul", flt, diff, f_diff, clamped)
    lit = b.id()
    b.emit("FAdd", flt, lit, f_amb, diff)
    color = load(vec4, v_color)
    tex_rgb = b.id()
    b.emit("VectorShuffle", vec3, tex_rgb, tex, tex, 0, 1, 2)
    col_rgb = b.id()
    b.emit("VectorShuffle", vec3, col_rgb, color, color, 0, 1, 2)
    rgb = b.id()
    b.emit("FMul", vec3, rgb, tex_rgb, col_rgb)
    lit_rgb = b.id()
    b.emit("VectorTimesScalar", vec3, lit_rgb, rgb, lit)
    fog = load(flt, v_fog)
    one_minus = b.id()
    b.emit("FSub", flt, one_minus, f_one, fog)
    near_part = b.id()
    b.emit("VectorTimesScalar", vec3, near_part, lit_rgb, one_minus)
    fog_color = load(vec3, v_fog_color)
    fog_part = b.id()
    b.emit("VectorTimesScalar", vec3, fog_part, fog_color, fog)
    final_rgb = b.id()
    b.emit("FAdd", vec3, final_rgb, near_part, fog_part)
    tex_a = b.id()
    b.emit("CompositeExtract", flt, tex_a, tex, 3)
    col_a = b.id()
    b.emit("CompositeExtract", flt, col_a, color, 3)
    alpha = b.id()
    b.emit("FMul", flt, alpha, tex_a, col_a)
    out = b.id()
    b.emit("CompositeConstruct", vec4, out, final_rgb, alpha)
    b.emit("Store", out_color, out)
    b.emit("Return")
    b.emit("FunctionEnd")
    return b.finish()


def main():
    vert = build_vertex()
    frag = build_fragment()
    scene_vert = build_scene_vertex()
    skinned_vert = build_skinned_vertex()
    scene_frag = build_scene_fragment()
    check(vert, "mvp.vert")
    check(frag, "mvp.frag")
    check(scene_vert, "scene.vert")
    check(skinned_vert, "skinned.vert")
    check(scene_frag, "scene.frag")
    out = Path(__file__).resolve().parent.parent / "shaders.hpp"
    out.write_text(
        "#pragma once\n"
        "// GENERATED by tools/build_shaders.py -- do not edit by hand.\n"
        "// SPIR-V 1.0 for shaders/mvp.vert, shaders/mvp.frag,\n"
        "// shaders/scene.vert, shaders/skinned.vert, shaders/scene.frag.\n"
        "// Scene/skinned layout: push constants {mat4 mvp; vec4 fogColor;\n"
        "// vec4 camPos; vec4 params;} (112 B), texture set0/binding0,\n"
        "// bones UBO set0/binding1 (mat4[64]). Regenerate from the GLSL\n"
        "// with glslangValidator when available; see the script.\n"
        "#include <cstdint>\n\n"
        "namespace gv::host {\n\n"
        + emit(vert, "kMvpVertexSpirv") + "\n\n"
        + emit(frag, "kMvpFragmentSpirv") + "\n\n"
        + emit(scene_vert, "kSceneVertexSpirv") + "\n\n"
        + emit(skinned_vert, "kSkinnedVertexSpirv") + "\n\n"
        + emit(scene_frag, "kSceneFragmentSpirv") + "\n\n"
        "}  // namespace gv::host\n"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
