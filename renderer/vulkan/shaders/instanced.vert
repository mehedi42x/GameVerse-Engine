#version 450
// Instanced plain-box vertex shader: one 24-vertex unit-box
// template + per-instance centre/size/rotY/colour. Repeated
// declared boxes (platforms, walls, crates) draw in one instanced
// call per texture instead of merged vertices per box.
layout(location = 0) in vec3 inPosition;   // unit box, -0.5..0.5
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;         // 0..1 per face
layout(location = 3) in vec3 inCenter;     // instance
layout(location = 4) in vec3 inSize;       // instance
layout(location = 5) in vec2 inRot;        // instance cos,sin rotY
layout(location = 6) in vec4 inColor;      // instance
layout(location = 0) out vec4 vColor;
layout(location = 1) out vec2 vUv;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vFog;
layout(location = 4) out vec3 vFogColor;
layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 fogColor;
    vec4 camPos;
    vec4 params;
} pc;
void main() {
    vec3 local = inPosition * inSize;
    float cr = inRot.x, sr = inRot.y;
    vec3 world = inCenter + vec3(local.x * cr + local.z * sr,
                                 local.y,
                                 -local.x * sr + local.z * cr);
    gl_Position = pc.mvp * vec4(world, 1.0);
    vColor = inColor;
    vec2 uvScale = abs(inNormal.x) > 0.5 ? inSize.zy
                 : abs(inNormal.y) > 0.5 ? inSize.xz : inSize.xy;
    vUv = inUv * uvScale;
    vNormal = vec3(inNormal.x * cr + inNormal.z * sr, inNormal.y,
                   -inNormal.x * sr + inNormal.z * cr);
    vFogColor = pc.fogColor.rgb;
    vec3 d = world - pc.camPos.xyz;
    float f = dot(d, d) * pc.params.x;
    vFog = f > 1.0 ? 1.0 : f;
}
