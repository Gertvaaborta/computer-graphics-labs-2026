#version 450
layout(binding=0,std140) uniform Scene {
    mat4 mvp, model, normalMatrix;
    vec4 eye, direction, sunlight, tint, specular, ambient;
    mat4 lightVP;
    vec4 bias;
} s;

layout(location=0) in vec3 P;
layout(location=1) in vec3 N;
layout(location=2) in vec2 tex;
layout(location=0) out vec4 color;
layout(binding=1) uniform sampler2D baseMap;
#ifdef SHADOWS
layout(binding=2) uniform sampler2DShadow depthMap;
float visibility(){
    vec4 q=s.lightVP*vec4(P,1);
    vec3 uvz=q.xyz/q.w;
    // Vulkan uses [0,1] for depth. Only XY need remapping.
    uvz.xy=uvz.xy*.5+.5;
    if(any(lessThan(uvz,vec3(0)))||any(greaterThan(uvz,vec3(1)))) return 1.;
    return texture(depthMap,vec3(uvz.xy,uvz.z-s.bias.x));
}
#endif
void main(){
    vec3 base=texture(baseMap,tex).rgb*s.tint.rgb;
    vec3 n=normalize(N);
    vec3 L=-s.direction.xyz;
    vec3 H=normalize(L+normalize(s.eye.xyz-P));
    float diffuse=max(dot(n,L),0.);
    float highlight=diffuse>0.?pow(max(dot(n,H),0.),s.specular.w):0.;
    vec3 direct=(base*diffuse+s.specular.rgb*highlight)*s.sunlight.rgb*s.sunlight.w;
#ifdef SHADOWS
    direct*=visibility();
#endif
    color=vec4(direct+s.ambient.rgb*s.ambient.w*base,1);
}
