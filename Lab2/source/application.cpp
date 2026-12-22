#include "application.hpp"
#include "vulkan/vulkan_core.h"

#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstring>
#include <iterator>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

auto& context = graphics::internal::context;
VkPipeline graphicPipeline;
VkPipelineLayout pipelineLayout;

VkBuffer vertexBuffer;
VmaAllocation vertexBufferAllocation;
VkBuffer indexBuffer;
VmaAllocation indexBufferAllocation;
VkBuffer uniformBuffer;
VmaAllocation uniformBufferAllocation;
VkDescriptorSetLayout descriptorSetLayout;
VkDescriptorPool descriptorPool;
VkDescriptorSet descriptorSet;

// Position and procedural flat normal for one triangle corner.
struct Vertex {
	float position[3];
	float normal[3];
	float surfaceColor[4]; // alpha selects the fixed environment material
};

// Pyramid geometry from Lab 1. Each face gets separate vertices so its
// procedurally generated normal remains flat at the edges.
constexpr glm::vec3 vertexPositions[5] = {
	{ 0.5f, -0.5f,  0.5f},   // 0
	{ 0.5f, -0.5f, -0.5f},   // 1
	{-0.5f, -0.5f, -0.5f},   // 2
	{-0.5f, -0.5f,  0.5f},   // 3
	{ 0.0f,  0.5f,  0.0f},   // 4 — вершина
};

constexpr uint16_t sourceIndices[] = {
	4, 0, 3,
	4, 1, 0,
	4, 2, 1,
	4, 3, 2,
	1, 2, 0,
	2, 3, 0,
};

const std::vector<Vertex> vertices = [] {
	std::vector<Vertex> result;
	result.reserve(std::size(sourceIndices) + 4);
	const glm::vec3 interiorPoint(0.0f, -0.25f, 0.0f);

	for (size_t i = 0; i < std::size(sourceIndices); i += 3) {
		glm::vec3 a = vertexPositions[sourceIndices[i + 0]];
		glm::vec3 b = vertexPositions[sourceIndices[i + 1]];
		glm::vec3 c = vertexPositions[sourceIndices[i + 2]];
		glm::vec3 normal = glm::normalize(glm::cross(b - a, c - a));
		const glm::vec3 faceCenter = (a + b + c) / 3.0f;

		// Keep the normal and triangle winding directed away from the pyramid.
		if (glm::dot(normal, faceCenter - interiorPoint) < 0.0f) {
			std::swap(b, c);
			normal = -normal;
		}

		for (const glm::vec3& position : {a, b, c}) {
			result.push_back(Vertex{
				{position.x, position.y, position.z},
				{normal.x, normal.y, normal.z},
				{1.0f, 1.0f, 1.0f, 0.0f}
			});
		}
	}

	// A neutral floor provides a clear reference for the pyramid's base and sides.
	constexpr float floorY = -0.51f;
	constexpr float floorHalfSize = 6.0f;
	constexpr float floorColor[4] = {0.42f, 0.48f, 0.54f, 1.0f};
	constexpr glm::vec3 floorCorners[4] = {
		{-floorHalfSize, floorY, -floorHalfSize},
		{-floorHalfSize, floorY,  floorHalfSize},
		{ floorHalfSize, floorY,  floorHalfSize},
		{ floorHalfSize, floorY, -floorHalfSize},
	};
	for (const glm::vec3& position : floorCorners) {
		result.push_back(Vertex{
			{position.x, position.y, position.z},
			{0.0f, 1.0f, 0.0f},
			{floorColor[0], floorColor[1], floorColor[2], floorColor[3]}
		});
	}

	return result;
}();

const std::vector<uint16_t> indices = [] {
	std::vector<uint16_t> result;
	result.reserve(vertices.size());

	// Floor first: upward-facing triangles, then the pyramid's 18 vertices.
	constexpr uint16_t floorVertexStart = static_cast<uint16_t>(std::size(sourceIndices));
	result.insert(result.end(), {
		floorVertexStart + 0, floorVertexStart + 1, floorVertexStart + 2,
		floorVertexStart + 0, floorVertexStart + 2, floorVertexStart + 3,
	});
	for (uint16_t i = 0; i < std::size(sourceIndices); ++i) {
		result.push_back(i);
	}
	return result;
}();

constexpr uint32_t floorIndexCount = 6;
constexpr uint32_t pyramidIndexCount = static_cast<uint32_t>(std::size(sourceIndices));

const VkVertexInputBindingDescription bindingDescription = {
	.binding = 0,
	.stride = sizeof(Vertex),
	.inputRate = VK_VERTEX_INPUT_RATE_VERTEX
};

const VkVertexInputAttributeDescription attributeDescriptions[] = {
	{
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position)
	},
	{
		.location = 1,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, normal)
	},
	{
		.location = 2,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32A32_SFLOAT,
		.offset = offsetof(Vertex, surfaceColor)
	},
};

struct SceneUniforms {
	glm::mat4 modelViewProjection;
	glm::mat4 model;
	glm::mat4 normalMatrix;
	glm::vec4 cameraPosition;
	glm::vec4 lightDirection;
	glm::vec4 lightColorIntensity;
	glm::vec4 materialAlbedo;
	glm::vec4 materialSpecular;
	glm::vec4 ambientColorIntensity;
};
static_assert(sizeof(SceneUniforms) == 288, "std140 scene uniform layout mismatch");

struct SceneState {
	glm::vec3 cameraPosition{2.4f, 1.8f, 3.2f};
	glm::vec3 cameraRotationDegrees{-24.7f, -126.9f, 0.0f}; // pitch, yaw, roll
	float fieldOfViewDegrees = 45.0f;
	glm::vec3 lightDirection{-1.0f, -1.0f, -0.15f}; // direction light travels
	glm::vec3 lightColor{1.0f, 0.96f, 0.88f};
	float lightIntensity = 1.5f;
	glm::vec3 albedo{0.72f, 0.35f, 0.18f};
	glm::vec3 specularColor{1.0f, 1.0f, 1.0f};
	float shininess = 32.0f;
	glm::vec3 ambientColor{1.0f, 1.0f, 1.0f};
	float ambientIntensity = 0.08f;
};

SceneState state;

namespace application {

namespace {

GLFWwindow* window = nullptr;

bool mouseButtonHeld = false;
double lastMouseX = 0.0;
double lastMouseY = 0.0;

// При 90° ось поворота совпадает с направлением взгляда и матрица
// вырождается — объект переворачивается вверх ногами.
constexpr float maxPitchDegrees = 89.0f;

} // namespace

// Запоминаем окно и подписываемся на события мыши для вращения камеры.
void attachWindow(GLFWwindow* const glfwWindow) {
	window = glfwWindow;

	glfwSetMouseButtonCallback(window, [](GLFWwindow*, int button, int action, int) {
		application::onMouseButton(button, action);
	});

	glfwSetCursorPosCallback(window, [](GLFWwindow*, double xpos, double ypos) {
		application::onCursorPos(xpos, ypos);
	});
}

// Вращение по зажатой левой кнопке мыши.
void onMouseButton(int button, int action) {
	if (button != GLFW_MOUSE_BUTTON_LEFT) {
		return;
	}

	mouseButtonHeld = (action == GLFW_PRESS);

	if (mouseButtonHeld && window != nullptr) {
		glfwGetCursorPos(window, &lastMouseX, &lastMouseY);
	}
}

// Dragging over the scene rotates the camera; dragging over ImGui edits controls.
void onCursorPos(double xpos, double ypos) {
	if (!mouseButtonHeld) {
		return;
	}

	if (ImGui::GetIO().WantCaptureMouse) {
		lastMouseX = xpos;
		lastMouseY = ypos;
		return;
	}

	const double dx = xpos - lastMouseX;
	const double dy = ypos - lastMouseY;

	lastMouseX = xpos;
	lastMouseY = ypos;

	constexpr double mouseSensitivity = 0.3;
	state.cameraRotationDegrees.y += static_cast<float>(dx * mouseSensitivity);
	state.cameraRotationDegrees.x += static_cast<float>(dy * mouseSensitivity);

	state.cameraRotationDegrees.x = glm::clamp(
		state.cameraRotationDegrees.x, -maxPitchDegrees, maxPitchDegrees
	);
}

} // namespace application

// Чтение бинарного файла целиком (для скомпилированных шейдеров).
std::vector<char> readFile(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path.string() << '\n';
		return {};
	}

	const std::streampos end = file.tellg();
	if (end <= std::streampos(0)) {
		std::cerr << "Shader file is empty or unreadable: " << path.string() << '\n';
		return {};
	}

	const auto fileSize = static_cast<std::streamsize>(end);
	std::vector<char> buffer(static_cast<size_t>(fileSize));
	file.seekg(0);
	if (!file.read(buffer.data(), fileSize)) {
		std::cerr << "Failed to read shader file: " << path.string() << '\n';
		return {};
	}

	return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& shaderCode) {
	VkShaderModuleCreateInfo shaderModuleCreateInfo{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = shaderCode.size(),
		.pCode = reinterpret_cast<const uint32_t*>(shaderCode.data())
	};
	VkShaderModule shaderModule;

	if (vkCreateShaderModule(
		context.device, &shaderModuleCreateInfo,
		nullptr, &shaderModule
	) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module\n";
		return nullptr;
	}
	
	return shaderModule;
}

VkPipeline createGraphicPipeline(VkShaderModule vertShaderModule, VkShaderModule fragShaderModule) {
	VkPipelineShaderStageCreateInfo vertPipelineShaderStageCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertShaderModule,
		.pName = "main"
	};

	VkPipelineShaderStageCreateInfo fragPipelineShaderStageCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
		.module = fragShaderModule,
		.pName = "main"
	};

	VkPipelineShaderStageCreateInfo shaderStages[] = {
		vertPipelineShaderStageCreateInfo,
		fragPipelineShaderStageCreateInfo
	};

	VkPipelineVertexInputStateCreateInfo pipelineVertexInputStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &bindingDescription,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributeDescriptions
	};

	VkPipelineInputAssemblyStateCreateInfo pipelineInputAssemblyStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE
	};

	VkPipelineViewportStateCreateInfo pipelineViewportStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1
	};

	VkPipelineRasterizationStateCreateInfo pipelineRasterizationStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0
	};

	VkPipelineMultisampleStateCreateInfo pipelineMultisampleStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE
	};

	VkPipelineColorBlendAttachmentState pipelineColorBlendAttachmentState{
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
			VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};

	VkPipelineColorBlendStateCreateInfo pipelineColorBlendStateCreateInfo {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &pipelineColorBlendAttachmentState
	};

	std::vector<VkDynamicState> dynamicState = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR
	};

	VkPipelineDynamicStateCreateInfo pipelineDynamicStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(dynamicState.size()),
		.pDynamicStates = dynamicState.data()
	};

	VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptorSetLayout,
		.pushConstantRangeCount = 0,
		.pPushConstantRanges = nullptr
	};

	if (vkCreatePipelineLayout(
		context.device, &pipelineLayoutCreateInfo,
		nullptr, &pipelineLayout
	) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return nullptr;
	}

	VkPipelineDepthStencilStateCreateInfo pipelineDepthStencilStateCreateInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	VkGraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = shaderStages,
		.pVertexInputState = &pipelineVertexInputStateCreateInfo,
		.pInputAssemblyState = &pipelineInputAssemblyStateCreateInfo,
		.pViewportState = &pipelineViewportStateCreateInfo,
		.pRasterizationState = &pipelineRasterizationStateCreateInfo,
		.pMultisampleState = &pipelineMultisampleStateCreateInfo,
		.pDepthStencilState = &pipelineDepthStencilStateCreateInfo,
		.pColorBlendState = &pipelineColorBlendStateCreateInfo,
		.pDynamicState = &pipelineDynamicStateCreateInfo,
		.layout = pipelineLayout,
		.renderPass = context.render_pass,
		.subpass = 0,
		.basePipelineHandle = VK_NULL_HANDLE
	};

	

	if (vkCreateGraphicsPipelines(
		context.device, VK_NULL_HANDLE, 1,
		&graphicsPipelineCreateInfo, nullptr, &graphicPipeline
	) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphic pipeline\n";
		return nullptr;
	}
	return graphicPipeline;
}

// Создание буфера, доступного из CPU: память выделяется VMA, данные
// копируются в отображённую память и отображение снимается.
bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      const void* data, VkBuffer* buffer,
                      VmaAllocation* allocation) {
	const VkBufferCreateInfo bufferInfo{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE
	};

	const VmaAllocationCreateInfo allocInfo{
		.usage = VMA_MEMORY_USAGE_CPU_TO_GPU
	};

	if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo,
						buffer, allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate buffer\n";
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(context.allocator, *allocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map buffer memory\n";
		return false;
	}

	if (data != nullptr) {
		std::memcpy(mapped, data, static_cast<size_t>(size));
		vmaFlushAllocation(context.allocator, *allocation, 0, size);
	}

	vmaUnmapMemory(context.allocator, *allocation);

	return true;
}

bool createVertexBuffer() {
	return createHostBuffer(
		vertices.size() * sizeof(Vertex),
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
		vertices.data(),
		&vertexBuffer, &vertexBufferAllocation
	);
}

bool createIndexBuffer() {
	return createHostBuffer(
		indices.size() * sizeof(uint16_t),
		VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
		indices.data(),
		&indexBuffer, &indexBufferAllocation
	);
}

bool createUniformResources() {
	if (!createHostBuffer(
		sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
		&uniformBuffer, &uniformBufferAllocation)) {
		return false;
	}

	VkDescriptorSetLayoutBinding uniformBinding{};
	uniformBinding.binding = 0;
	uniformBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	uniformBinding.descriptorCount = 1;
	uniformBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	VkDescriptorSetLayoutCreateInfo layoutInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &uniformBinding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr,
		&descriptorSetLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize poolSize{
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
	};
	VkDescriptorPoolCreateInfo poolInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &poolSize,
	};
	if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr,
		&descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor pool\n";
		return false;
	}

	VkDescriptorSetAllocateInfo setInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptorPool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptorSetLayout,
	};
	if (vkAllocateDescriptorSets(context.device, &setInfo, &descriptorSet) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo bufferInfo{
		.buffer = uniformBuffer,
		.offset = 0,
		.range = sizeof(SceneUniforms),
	};
	VkWriteDescriptorSet write{};
	write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	write.dstSet = descriptorSet;
	write.dstBinding = 0;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	write.pBufferInfo = &bufferInfo;
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	return true;
}

bool updateUniformBuffer(const SceneUniforms& uniforms) {
	void* mapped = nullptr;
	if (vmaMapMemory(context.allocator, uniformBufferAllocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map scene uniform buffer\n";
		return false;
	}

	std::memcpy(mapped, &uniforms, sizeof(uniforms));
	const VkResult flushResult = vmaFlushAllocation(
		context.allocator, uniformBufferAllocation, 0, sizeof(uniforms));
	vmaUnmapMemory(context.allocator, uniformBufferAllocation);
	if (flushResult != VK_SUCCESS) {
		std::cerr << "Failed to flush scene uniform buffer\n";
		return false;
	}
	return true;
}

namespace application {

bool initialize() {
	if (!createVertexBuffer()) {
		return false;
	}

	if (!createIndexBuffer()) {
		return false;
	}
	if (!createUniformResources()) {
		return false;
	}

	const std::filesystem::path shaderDir(CG_SHADER_DIR);
	auto vertShaderCode = readFile(shaderDir / "pyramid.vert.spv");
	auto fragShaderCode = readFile(shaderDir / "pyramid.frag.spv");
	if (vertShaderCode.empty() || fragShaderCode.empty()) {
		return false;
	}

	auto vertShaderModule = createShaderModule(vertShaderCode);
	if (vertShaderModule == nullptr) {
		vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
		return false;
	}

	auto fragShaderModule = createShaderModule(fragShaderCode);
	if (fragShaderModule == nullptr) {
		vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
		vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
		return false;
	}

	graphicPipeline = createGraphicPipeline(vertShaderModule, fragShaderModule);
	vkDestroyShaderModule(context.device, vertShaderModule, nullptr);
	vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
	if (graphicPipeline == nullptr) {
		return false;
	}
	return true;
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);
	if (descriptorPool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
	}
	if (descriptorSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
	}
	vmaDestroyBuffer(context.allocator, vertexBuffer, vertexBufferAllocation);
	vmaDestroyBuffer(context.allocator, indexBuffer, indexBufferAllocation);
	vmaDestroyBuffer(context.allocator, uniformBuffer, uniformBufferAllocation);
	vkDestroyPipeline(context.device, graphicPipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
}

// Lab 2 base controls: camera, one directional light, Blinn-Phong material,
// and ambient light.
static void drawControlPanel() {
	static bool initialSizeApplied = false;
	if (!initialSizeApplied) {
		ImGui::SetNextWindowSize(ImVec2(390.0f, 600.0f), ImGuiCond_Always);
		initialSizeApplied = true;
	}
	ImGui::Begin("Camera and Lighting");

	ImGui::TextUnformatted("Камера");
	ImGui::DragFloat3("Позиция камеры", &state.cameraPosition.x, 0.03f, -10.0f, 10.0f, "%.2f");
	ImGui::DragFloat("Наклон (pitch)", &state.cameraRotationDegrees.x, 0.3f,
		-89.0f, 89.0f, "%.1f°");
	ImGui::DragFloat("Поворот (yaw)", &state.cameraRotationDegrees.y, 0.3f,
		-180.0f, 180.0f, "%.1f°");
	ImGui::DragFloat("Крен (roll)", &state.cameraRotationDegrees.z, 0.3f,
		-180.0f, 180.0f, "%.1f°");
	ImGui::SliderFloat("Угол обзора", &state.fieldOfViewDegrees, 20.0f, 100.0f, "%.1f°");
	if (ImGui::Button("Сбросить камеру")) {
		state.cameraPosition = {2.4f, 1.8f, 3.2f};
		state.cameraRotationDegrees = {-24.7f, -126.9f, 0.0f};
		state.fieldOfViewDegrees = 45.0f;
	}

	ImGui::Separator();
	ImGui::TextUnformatted("Направленный источник света");
	ImGui::DragFloat3("Направление лучей", &state.lightDirection.x, 0.02f,
		-1.0f, 1.0f, "%.2f");
	ImGui::ColorEdit3("Цвет света", &state.lightColor.x);
	ImGui::SliderFloat("Интенсивность света", &state.lightIntensity, 0.0f, 5.0f, "%.2f");

	ImGui::Separator();
	ImGui::TextUnformatted("Материал: модель Блинна-Фонга");
	ImGui::ColorEdit3("Альбедо", &state.albedo.x);
	ImGui::ColorEdit3("Цвет блика", &state.specularColor.x);
	ImGui::SliderFloat("Коэффициент блика", &state.shininess, 1.0f, 128.0f, "%.1f");

	ImGui::Separator();
	ImGui::TextUnformatted("Рассеянный свет");
	ImGui::ColorEdit3("Цвет ambient", &state.ambientColor.x);
	ImGui::SliderFloat("Интенсивность ambient", &state.ambientIntensity, 0.0f, 1.0f, "%.2f");

	ImGui::End();
}

void update(double time) {
	(void)time;
	drawControlPanel();
}

void render(const graphics::internal::FrameData& fd) {
	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin);

	const VkClearValue clears[2] = {
		{ .color = { { 0.1f, 0.1f, 0.1f, 1.0f } } },
		{ .depthStencil = { .depth = 1.0f, .stencil = 0 } },
	};

	const VkRenderPassBeginInfo rp = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clears,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicPipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

	const VkViewport viewport = {
		0.0f, 0.0f,
		float(context.swapchain_extent.width), float(context.swapchain_extent.height),
		0.0f, 1.0f,
	};
	const VkRect2D scissor = { .offset = {0, 0}, .extent = context.swapchain_extent };
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	const VkDeviceSize bufferOffset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &bufferOffset);
	vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT16);

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);
	const float fovRadians = glm::radians(state.fieldOfViewDegrees);
	glm::mat4 projection = glm::perspective(fovRadians, aspect, 0.1f, 100.0f);
	// GLM uses an upward clip-space Y; Vulkan's viewport has a downward Y axis.
	projection[1][1] *= -1.0f;

	const float yaw = glm::radians(state.cameraRotationDegrees.y);
	const float pitch = glm::radians(state.cameraRotationDegrees.x);
	const glm::vec3 cameraForward = glm::normalize(glm::vec3(
		std::cos(pitch) * std::cos(yaw),
		std::sin(pitch),
		std::cos(pitch) * std::sin(yaw)
	));
	const glm::mat4 roll = glm::rotate(glm::mat4(1.0f),
		glm::radians(state.cameraRotationDegrees.z), cameraForward);
	const glm::vec3 cameraUp = glm::vec3(roll * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f));
	const glm::mat4 view = glm::lookAt(
		state.cameraPosition, state.cameraPosition + cameraForward, cameraUp);
	const glm::mat4 model(1.0f);

	glm::vec3 lightDirection = state.lightDirection;
	if (glm::dot(lightDirection, lightDirection) < 1e-8f) {
		lightDirection = {0.0f, -1.0f, 0.0f};
	} else {
		lightDirection = glm::normalize(lightDirection);
	}

	const SceneUniforms uniforms{
		.modelViewProjection = projection * view * model,
		.model = model,
		.normalMatrix = glm::transpose(glm::inverse(model)),
		.cameraPosition = glm::vec4(state.cameraPosition, 1.0f),
		.lightDirection = glm::vec4(lightDirection, 0.0f),
		.lightColorIntensity = glm::vec4(state.lightColor, state.lightIntensity),
		.materialAlbedo = glm::vec4(state.albedo, 1.0f),
		.materialSpecular = glm::vec4(state.specularColor, state.shininess),
		.ambientColorIntensity = glm::vec4(state.ambientColor, state.ambientIntensity),
	};
	updateUniformBuffer(uniforms);

	vkCmdDrawIndexed(fd.command_buffer, floorIndexCount, 1, 0, 0, 0);
	vkCmdDrawIndexed(fd.command_buffer, pyramidIndexCount, 1,
		floorIndexCount, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
