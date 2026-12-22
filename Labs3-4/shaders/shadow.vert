#version 450
layout(binding=0,std140) uniform Scene {
    mat4 mvp, model, normalMatrix;
    vec4 eye, direction, sunlight, tint, specular, ambient;
    mat4 lightVP;
    vec4 bias;
} s;

layout(location=0) in vec3 position;
void main(){
    gl_Position=s.lightVP*s.model*vec4(position,1);
}
