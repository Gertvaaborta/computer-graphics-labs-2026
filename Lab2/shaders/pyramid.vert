#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inSurfaceColor;

layout(set = 0, binding = 0) uniform SceneData {
	mat4 modelViewProjection;
	mat4 model;
	mat4 normalMatrix;
	vec4 cameraPosition;
	vec4 lightDirection;
	vec4 lightColorIntensity;
	vec4 materialAlbedo;
	vec4 materialSpecular;
	vec4 ambientColorIntensity;
} scene;

layout(location = 0) out vec3 fragPosition;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec4 fragSurfaceColor;

void main() {
	vec4 worldPosition = scene.model * vec4(inPosition, 1.0);
	gl_Position = scene.modelViewProjection * vec4(inPosition, 1.0);
	fragPosition = worldPosition.xyz;
	fragNormal = normalize((scene.normalMatrix * vec4(inNormal, 0.0)).xyz);
	fragSurfaceColor = inSurfaceColor;
}
