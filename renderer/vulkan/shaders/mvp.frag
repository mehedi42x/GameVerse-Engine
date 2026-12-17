#version 450
// GameVerse native host MVP fragment shader (reference GLSL).
// See mvp.vert for how the embedded SPIR-V is produced.
layout(location = 0) in vec3 inColor;
layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(inColor, 1.0);
}
