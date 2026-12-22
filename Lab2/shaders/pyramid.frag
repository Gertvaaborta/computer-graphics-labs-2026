#version 450

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec4 fragSurfaceColor;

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

layout(location = 0) out vec4 outColor;

void main() {
	vec3 normal = normalize(fragNormal);
	vec3 light = normalize(-scene.lightDirection.xyz);
	vec3 view = normalize(scene.cameraPosition.xyz - fragPosition);
	vec3 halfVector = normalize(light + view);

	float diffuseFactor = max(dot(normal, light), 0.0);
	float specularFactor = 0.0;
	if (diffuseFactor > 0.0) {
		specularFactor = pow(
			max(dot(normal, halfVector), 0.0),
			max(scene.materialSpecular.w, 1.0)
		);
	}

	vec3 albedo = mix(
		scene.materialAlbedo.rgb,
		fragSurfaceColor.rgb,
		fragSurfaceColor.a
	);
	if (fragSurfaceColor.a > 0.5) {
		// A subtle one-unit grid makes the floor orientation and contact point clear.
		vec2 gridDistance = abs(fract(fragPosition.xz + 0.5) - 0.5) /
			max(fwidth(fragPosition.xz), vec2(0.0001));
		float gridLine = 1.0 - min(min(gridDistance.x, gridDistance.y), 1.0);
		albedo = mix(albedo, albedo * 0.62, gridLine * 0.35);
	}
	vec3 lightColor = scene.lightColorIntensity.rgb * scene.lightColorIntensity.w;
	vec3 ambient = albedo * scene.ambientColorIntensity.rgb * scene.ambientColorIntensity.w;
	vec3 diffuse = albedo * lightColor * diffuseFactor;
	vec3 specular = scene.materialSpecular.rgb * lightColor * specularFactor;

	outColor = vec4(ambient + diffuse + specular, 1.0);
}
