#version 450
// GPU-skinned protected Boy/Girl vertex shader (reference GLSL;
// SPIR-V assembled by ../tools/build_shaders.py). 4 influences,
// bone matrices in a uniform buffer (64 joints max, shipped rigs
// have 52). CPU fallback with identical blending: gv/scene_render.hpp
// cpuSkin().
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4 inWeights;  // UNORM, sums to ~1
layout(location = 0) out vec4 vColor;
layout(location = 1) out vec2 vUv;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vFog;
layout(location = 4) out vec3 vFogColor;
layout(set = 0, binding = 1) uniform Bones {
    mat4 bones[64];
} uBones;
layout(push_constant) uniform PushConstants {
    mat4 mvp;       // view-projection * character model
    vec4 fogColor;
    vec4 camPos;
    vec4 params;    // y = cos(yaw), z = sin(yaw), w = fog factor
} pc;
void main() {
    mat4 skin = inWeights.x * uBones.bones[inJoints.x]
              + inWeights.y * uBones.bones[inJoints.y]
              + inWeights.z * uBones.bones[inJoints.z]
              + inWeights.w * uBones.bones[inJoints.w];
    gl_Position = pc.mvp * (skin * vec4(inPosition, 1.0));
    vec3 n = (skin * vec4(inNormal, 0.0)).xyz;
    // Model rotation is yaw-only; rotate the normal to world space.
    vNormal = vec3(n.x * pc.params.y + n.z * pc.params.z, n.y,
                   -n.x * pc.params.z + n.z * pc.params.y);
    vColor = vec4(1.0);
    vUv = inUv;
    vFogColor = pc.fogColor.rgb;
    vFog = pc.params.w;
}
