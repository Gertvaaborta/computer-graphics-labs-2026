#version 450
layout(binding=0,std140) uniform Scene {
    mat4 mvp, model, normalMatrix;
    vec4 eye, direction, sunlight, tint, specular, ambient;
    mat4 lightVP;
    vec4 bias;
} s;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=0) out vec3 P;
layout(location=1) out vec3 N;
layout(location=2) out vec2 tex;
void main(){
    gl_Position=s.mvp*vec4(position,1);
    P=(s.model*vec4(position,1)).xyz;
    N=mat3(s.normalMatrix)*normal;
    tex=uv;
}
