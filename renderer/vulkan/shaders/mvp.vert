#version 450
// GameVerse native host MVP vertex shader (reference GLSL).
// The shipped SPIR-V in ../shaders.hpp is assembled by
// ../tools/build_shaders.py and must stay semantically identical to this
// file. Regenerate with a real glslangValidator when one is available and
// replace the embedded words; the pipeline layout does not change.
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 0) out vec3 outColor;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
    vec4 tint;
} pc;

void main() {
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
    outColor = inColor * pc.tint.rgb;
}
