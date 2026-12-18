#version 450
// Textured scene vertex shader (reference GLSL; SPIR-V in
// ../shaders.hpp is assembled by ../tools/build_shaders.py).
// Scene vertices are world-space merged boxes (gv/scene_render.hpp).
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inColor;
layout(location = 0) out vec4 vColor;
layout(location = 1) out vec2 vUv;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vFog;
layout(location = 4) out vec3 vFogColor;
layout(push_constant) uniform PushConstants {
    mat4 mvp;       // view-projection (vertices already world-space)
    vec4 fogColor;  // rgb = declared sky colour
    vec4 camPos;    // xyz = camera world position
    vec4 params;    // x = 1/fogDist^2, y = cos(yaw), z = sin(yaw),
                    // w = precomputed character fog factor
} pc;
void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
    vColor = inColor;
    vUv = inUv;
    vNormal = inNormal;
    vFogColor = pc.fogColor.rgb;
    vec3 d = inPosition - pc.camPos.xyz;
    float f = dot(d, d) * pc.params.x;
    vFog = f > 1.0 ? 1.0 : f;
}
