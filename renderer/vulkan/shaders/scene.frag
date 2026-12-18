#version 450
// Textured scene/character fragment shader (reference GLSL).
// One directional light + declared-sky fog; texture is the declared
// procedural texture or the Boy/Girl atlas (set 0, binding 0).
layout(location = 0) in vec4 vColor;
layout(location = 1) in vec2 vUv;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in float vFog;
layout(location = 4) in vec3 vFogColor;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uTexture;
void main() {
    vec4 tex = texture(uTexture, vUv);
    float ndl = dot(vNormal, vec3(0.421, 0.842, 0.337));
    float lit = 0.55 + 0.45 * (ndl > 0.0 ? ndl : 0.0);
    vec3 rgb = tex.rgb * vColor.rgb * lit;
    rgb = rgb * (1.0 - vFog) + vFogColor * vFog;
    outColor = vec4(rgb, tex.a * vColor.a);
}
