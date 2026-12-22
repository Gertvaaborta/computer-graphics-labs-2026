#include "application.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"
#include <string>
#include <stdexcept>
void check(VkResult r) {
  if (r != VK_SUCCESS)
    throw std::runtime_error("Vulkan error " + std::to_string(int(r)));
}

#include "vulkan/vulkan_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <imgui.h>
#include <iostream>
#include <iterator>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

auto &context = graphics::internal::context;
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
  float uv[2];
};

// Pyramid geometry from Lab 1. Each face gets separate vertices so its
// procedurally generated normal remains flat at the edges.
constexpr glm::vec3 vertexPositions[5] = {
    {0.5f, -0.5f, 0.5f},   // 0
    {0.5f, -0.5f, -0.5f},  // 1
    {-0.5f, -0.5f, -0.5f}, // 2
    {-0.5f, -0.5f, 0.5f},  // 3
    {0.0f, 0.5f, 0.0f},    // 4 — вершина
};

constexpr uint16_t sourceIndices[] = {
    4, 0, 3, 4, 1, 0, 4, 2, 1, 4, 3, 2, 1, 2, 0, 2, 3, 0,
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

    int corner = 0;
    for (const glm::vec3 &position : {a, b, c}) {
      glm::vec2 uv = i < 12 ? glm::vec2(corner == 0 ? .5f : float(corner - 1),
                                        corner == 0 ? 0.f : 1.f)
                            : glm::vec2(position.x + .5f, position.z + .5f);
      ++corner;
      result.push_back(Vertex{{position.x, position.y, position.z},
                              {normal.x, normal.y, normal.z},
                              {uv.x, uv.y}});
    }
  }

  // A neutral floor provides a clear reference for the pyramid's base and
  // sides.
  constexpr float floorY = -0.51f;
  constexpr float floorHalfSize = 6.0f;
  constexpr glm::vec3 floorCorners[4] = {
      {-floorHalfSize, floorY, -floorHalfSize},
      {-floorHalfSize, floorY, floorHalfSize},
      {floorHalfSize, floorY, floorHalfSize},
      {floorHalfSize, floorY, -floorHalfSize},
  };
  for (const glm::vec3 &position : floorCorners) {
    result.push_back(Vertex{{position.x, position.y, position.z},
                            {0.0f, 1.0f, 0.0f},
                            {position.x * .5f, position.z * .5f}});
  }

  return result;
}();

const std::vector<uint16_t> indices = [] {
  std::vector<uint16_t> result;
  result.reserve(vertices.size());

  // Floor first: upward-facing triangles, then the pyramid's 18 vertices.
  constexpr uint16_t floorVertexStart =
      static_cast<uint16_t>(std::size(sourceIndices));
  result.insert(result.end(), {
                                  floorVertexStart + 0,
                                  floorVertexStart + 1,
                                  floorVertexStart + 2,
                                  floorVertexStart + 0,
                                  floorVertexStart + 2,
                                  floorVertexStart + 3,
                              });
  for (uint16_t i = 0; i < std::size(sourceIndices); ++i) {
    result.push_back(i);
  }
  return result;
}();

constexpr uint32_t floorIndexCount = 6;
constexpr uint32_t pyramidIndexCount =
    static_cast<uint32_t>(std::size(sourceIndices));

const VkVertexInputBindingDescription bindingDescription = {
    .binding = 0,
    .stride = sizeof(Vertex),
    .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};

const VkVertexInputAttributeDescription attributeDescriptions[] = {
    {.location = 0,
     .binding = 0,
     .format = VK_FORMAT_R32G32B32_SFLOAT,
     .offset = offsetof(Vertex, position)},
    {.location = 1,
     .binding = 0,
     .format = VK_FORMAT_R32G32B32_SFLOAT,
     .offset = offsetof(Vertex, normal)},
    {.location = 2,
     .binding = 0,
     .format = VK_FORMAT_R32G32_SFLOAT,
     .offset = offsetof(Vertex, uv)},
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
  glm::mat4 lightVP;
  glm::vec4 bias;
};
static_assert(sizeof(SceneUniforms) == 368,
              "std140 scene uniform layout mismatch");

struct SceneState {
  glm::vec3 cameraPosition{2.4f, 1.8f, 3.2f};
  glm::vec3 cameraRotationDegrees{-24.7f, -126.9f, 0.0f}; // pitch, yaw, roll
  float fieldOfViewDegrees = 36.0f;
  glm::vec3 lightDirection{0.85f, -0.92f, -0.65f}; // direction light travels
  glm::vec3 lightColor{1.0f, 0.96f, 0.88f};
  float lightIntensity = 1.5f;
  glm::vec3 albedo{1.f, .76f, .52f};
  glm::vec3 specularColor{1.0f, 1.0f, 1.0f};
  float shininess = 32.0f;
  glm::vec3 ambientColor{1.0f, 1.0f, 1.0f};
  float ambientIntensity = 0.28f;
};

SceneState state;

namespace application {

namespace {

GLFWwindow *window = nullptr;

bool mouseButtonHeld = false;
double lastMouseX = 0.0;
double lastMouseY = 0.0;

// При 90° ось поворота совпадает с направлением взгляда и матрица
// вырождается — объект переворачивается вверх ногами.
constexpr float maxPitchDegrees = 89.0f;

} // namespace

// Запоминаем окно и подписываемся на события мыши для вращения камеры.
void attachWindow(GLFWwindow *const glfwWindow) {
  window = glfwWindow;

  glfwSetMouseButtonCallback(window,
                             [](GLFWwindow *, int button, int action, int) {
                               application::onMouseButton(button, action);
                             });

  glfwSetCursorPosCallback(window, [](GLFWwindow *, double xpos, double ypos) {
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

// Dragging over the scene rotates the camera; dragging over ImGui edits
// controls.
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

  state.cameraRotationDegrees.x = glm::clamp(state.cameraRotationDegrees.x,
                                             -maxPitchDegrees, maxPitchDegrees);
}

} // namespace application

// Чтение бинарного файла целиком (для скомпилированных шейдеров).
std::vector<char> readFile(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::ate | std::ios::binary);
  if (!file) {
    std::cerr << "Failed to open shader file: " << path.string() << '\n';
    return {};
  }

  const std::streampos end = file.tellg();
  if (end <= std::streampos(0)) {
    std::cerr << "Shader file is empty or unreadable: " << path.string()
              << '\n';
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

VkShaderModule createShaderModule(const std::vector<char> &shaderCode) {
  VkShaderModuleCreateInfo shaderModuleCreateInfo{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = shaderCode.size(),
      .pCode = reinterpret_cast<const uint32_t *>(shaderCode.data())};
  VkShaderModule shaderModule;

  if (vkCreateShaderModule(context.device, &shaderModuleCreateInfo, nullptr,
                           &shaderModule) != VK_SUCCESS) {
    std::cerr << "Failed to create Vulkan shader module\n";
    return nullptr;
  }

  return shaderModule;
}

VkPipeline createGraphicPipeline(VkShaderModule vertShaderModule,
                                 VkShaderModule fragShaderModule) {
  const bool depth = !fragShaderModule;
  VkPipeline result{};
  VkPipelineShaderStageCreateInfo vertPipelineShaderStageCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .module = vertShaderModule,
      .pName = "main"};

  VkPipelineShaderStageCreateInfo fragPipelineShaderStageCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = fragShaderModule,
      .pName = "main"};

  VkPipelineShaderStageCreateInfo shaderStages[] = {
      vertPipelineShaderStageCreateInfo, fragPipelineShaderStageCreateInfo};

  VkPipelineVertexInputStateCreateInfo pipelineVertexInputStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &bindingDescription,
      .vertexAttributeDescriptionCount = depth ? 1u : 3u,
      .pVertexAttributeDescriptions = attributeDescriptions};

  VkPipelineInputAssemblyStateCreateInfo pipelineInputAssemblyStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .primitiveRestartEnable = VK_FALSE};

  VkPipelineViewportStateCreateInfo pipelineViewportStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1};

  VkPipelineRasterizationStateCreateInfo pipelineRasterizationStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = VK_FALSE,
      .rasterizerDiscardEnable = VK_FALSE,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_CLOCKWISE,
      .depthBiasEnable = VK_FALSE,
      .lineWidth = 1.0};

  VkPipelineMultisampleStateCreateInfo pipelineMultisampleStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      .sampleShadingEnable = VK_FALSE};

  VkPipelineColorBlendAttachmentState pipelineColorBlendAttachmentState{
      .blendEnable = VK_FALSE,
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};

  VkPipelineColorBlendStateCreateInfo pipelineColorBlendStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .logicOpEnable = VK_FALSE,
      .attachmentCount = 1,
      .pAttachments = &pipelineColorBlendAttachmentState};

  std::vector<VkDynamicState> dynamicState = {VK_DYNAMIC_STATE_VIEWPORT,
                                              VK_DYNAMIC_STATE_SCISSOR};

  VkPipelineDynamicStateCreateInfo pipelineDynamicStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = static_cast<uint32_t>(dynamicState.size()),
      .pDynamicStates = dynamicState.data()};

  VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &descriptorSetLayout,
      .pushConstantRangeCount = 0,
      .pPushConstantRanges = nullptr};

  if (!pipelineLayout &&
      vkCreatePipelineLayout(context.device, &pipelineLayoutCreateInfo, nullptr,
                             &pipelineLayout) != VK_SUCCESS) {
    std::cerr << "Failed to create Vulkan pipeline layout\n";
    return nullptr;
  }

  VkPipelineDepthStencilStateCreateInfo pipelineDepthStencilStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
  };

  VkPipelineRenderingCreateInfo dynamic{
      VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  dynamic.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
  if (depth)
    pipelineColorBlendStateCreateInfo.attachmentCount = 0;
  VkGraphicsPipelineCreateInfo graphicsPipelineCreateInfo{
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = depth ? &dynamic : nullptr,
      .stageCount = depth ? 1u : 2u,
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
      .renderPass = depth ? VK_NULL_HANDLE : context.render_pass,
      .subpass = 0,
      .basePipelineHandle = VK_NULL_HANDLE};

  if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                &graphicsPipelineCreateInfo, nullptr,
                                &result) != VK_SUCCESS) {
    std::cerr << "Failed to create Vulkan graphic pipeline\n";
    return nullptr;
  }
  return result;
}

// Создание буфера, доступного из CPU: память выделяется VMA, данные
// копируются в отображённую память и отображение снимается.
bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      const void *data, VkBuffer *buffer,
                      VmaAllocation *allocation) {
  const VkBufferCreateInfo bufferInfo{.sType =
                                          VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                      .size = size,
                                      .usage = usage,
                                      .sharingMode = VK_SHARING_MODE_EXCLUSIVE};

  const VmaAllocationCreateInfo allocInfo{.usage = VMA_MEMORY_USAGE_CPU_TO_GPU};

  if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, buffer,
                      allocation, nullptr) != VK_SUCCESS) {
    std::cerr << "Failed to allocate buffer\n";
    return false;
  }

  void *mapped = nullptr;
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

constexpr uint32_t resolution = 2048;
VkPipeline shadowPipeline{};
uint32_t stride;
float coverage = 8.f, bias = .00045f;
struct Image {
  VkImage handle{};
  VmaAllocation memory{};
  VkImageView view{};
  VkSampler sampler{};
  void create(uint32_t w, uint32_t h, bool depth) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_SRGB;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                      : VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VmaAllocationCreateInfo mem{};
    mem.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    check(vmaCreateImage(context.allocator, &ci, &mem, &handle, &memory,
                         nullptr));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = handle;
    vi.format = ci.format;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.subresourceRange = {VkImageAspectFlags(depth
                                                  ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                  : VK_IMAGE_ASPECT_COLOR_BIT),
                           0, 1, 0, 1};
    check(vkCreateImageView(context.device, &vi, nullptr, &view));
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW =
        depth ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
              : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.compareEnable = depth;
    si.compareOp = VK_COMPARE_OP_LESS;
    check(vkCreateSampler(context.device, &si, nullptr, &sampler));
  }
  void destroy() {
    vkDestroySampler(context.device, sampler, nullptr);
    vkDestroyImageView(context.device, view, nullptr);
    if (handle)
      vmaDestroyImage(context.allocator, handle, memory);
  }
} texture, shadow;

void transition(VkCommandBuffer cmd, Image &img, VkImageLayout from,
                VkImageLayout to, VkPipelineStageFlags src,
                VkPipelineStageFlags dst, VkAccessFlags before,
                VkAccessFlags after) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.oldLayout = from;
  b.newLayout = to;
  b.srcAccessMask = before;
  b.dstAccessMask = after;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img.handle;
  b.subresourceRange = {VkImageAspectFlags(&img == &shadow
                                               ? VK_IMAGE_ASPECT_DEPTH_BIT
                                               : VK_IMAGE_ASPECT_COLOR_BIT),
                        0, 1, 0, 1};
  vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
}

// Один временный буфер содержит вершины, индексы и пиксели PNG.
void upload() {
  int w, h, n;
  auto pixels = stbi_load("textures/slate.png", &w, &h, &n, 4);
  if (!pixels)
    throw std::runtime_error("Cannot load textures/slate.png");
  const size_t vb = vertices.size() * sizeof(Vertex),
               ib = indices.size() * sizeof(uint16_t);
  const size_t offset = (vb + ib + 3) & ~size_t(3);
  std::vector<unsigned char> data(offset + size_t(w) * h * 4);
  memcpy(data.data(), vertices.data(), vb);
  memcpy(data.data() + vb, indices.data(), ib);
  memcpy(data.data() + offset, pixels, size_t(w) * h * 4);
  stbi_image_free(pixels);
  VkBuffer staging;
  VmaAllocation allocation;
  if (!createHostBuffer(data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        data.data(), &staging, &allocation))
    throw std::runtime_error("Staging buffer");
  VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  poolInfo.queueFamilyIndex = context.graphics_queue_index;
  VkCommandPool pool;
  check(vkCreateCommandPool(context.device, &poolInfo, nullptr, &pool));
  VkCommandBufferAllocateInfo ai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  check(vkAllocateCommandBuffers(context.device, &ai, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd, &begin));
  auto copy = [&](size_t start, size_t size, VkBufferUsageFlags usage,
                  VkBuffer &buf, VmaAllocation &mem) {
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo info{};
    info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    check(vmaCreateBuffer(context.allocator, &ci, &info, &buf, &mem, nullptr));
    VkBufferCopy region{start, 0, size};
    vkCmdCopyBuffer(cmd, staging, buf, 1, &region);
  };
  copy(0, vb, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer,
       vertexBufferAllocation);
  copy(vb, ib, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer,
       indexBufferAllocation);
  VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  ready.dstAccessMask =
      VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &ready, 0,
                       nullptr, 0, nullptr);
  texture.create(w, h, false);
  transition(cmd, texture, VK_IMAGE_LAYOUT_UNDEFINED,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
             0, VK_ACCESS_TRANSFER_WRITE_BIT);
  VkBufferImageCopy region{};
  region.bufferOffset = offset;
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {uint32_t(w), uint32_t(h), 1};
  vkCmdCopyBufferToImage(cmd, staging, texture.handle,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
  transition(cmd, texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  check(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  check(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE));
  check(vkQueueWaitIdle(context.graphics_queue));
  vkDestroyCommandPool(context.device, pool, nullptr);
  vmaDestroyBuffer(context.allocator, staging, allocation);
  if constexpr (LAB == 4)
    shadow.create(resolution, resolution, true);
}

void descriptors() {
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(context.physical_device, &props);
  auto a = props.limits.minUniformBufferOffsetAlignment;
  stride = uint32_t((sizeof(SceneUniforms) + a - 1) / a * a);
  if (!createHostBuffer(2 * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
                        &uniformBuffer, &uniformBufferAllocation))
    throw std::runtime_error("UBO");
  constexpr uint32_t count = LAB == 4 ? 3 : 2;
  VkDescriptorSetLayoutBinding bindings[3]{};
  for (uint32_t i = 0; i < count; i++) {
    bindings[i].binding = i;
    bindings[i].descriptorCount = 1;
    bindings[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                   : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    bindings[i].stageFlags =
        i ? VK_SHADER_STAGE_FRAGMENT_BIT
          : VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = count;
  li.pBindings = bindings;
  check(vkCreateDescriptorSetLayout(context.device, &li, nullptr,
                                    &descriptorSetLayout));
  VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count - 1}};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 1;
  pi.poolSizeCount = 2;
  pi.pPoolSizes = sizes;
  check(vkCreateDescriptorPool(context.device, &pi, nullptr, &descriptorPool));
  VkDescriptorSetAllocateInfo ai{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = descriptorPool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &descriptorSetLayout;
  check(vkAllocateDescriptorSets(context.device, &ai, &descriptorSet));
  VkDescriptorBufferInfo buffer{uniformBuffer, 0, sizeof(SceneUniforms)};
  VkDescriptorImageInfo images[] = {
      {texture.sampler, texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {shadow.sampler, shadow.view,
       VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL}};
  for (uint32_t i = 0; i < count; i++) {
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = descriptorSet;
    write.dstBinding = i;
    write.descriptorCount = 1;
    write.descriptorType = bindings[i].descriptorType;
    if (i)
      write.pImageInfo = &images[i - 1];
    else
      write.pBufferInfo = &buffer;
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
  }
}

namespace application {
bool initialize() {
  try {
    upload();
    descriptors();
    auto load = [](const char *path) {
      auto bytes = readFile(path);
      if (bytes.empty())
        throw std::runtime_error(path);
      auto mod = createShaderModule(bytes);
      if (!mod)
        throw std::runtime_error(path);
      return mod;
    };
    auto vert = load("shaders/pyramid.vert.spv");
    auto frag =
        load(LAB == 3 ? "shaders/pyramid.frag.spv" : "shaders/lit.frag.spv");
    graphicPipeline = createGraphicPipeline(vert, frag);
    vkDestroyShaderModule(context.device, vert, nullptr);
    vkDestroyShaderModule(context.device, frag, nullptr);
    if (!graphicPipeline)
      return false;
    if constexpr (LAB == 4) {
      auto vs = load("shaders/shadow.vert.spv");
      shadowPipeline = createGraphicPipeline(vs, VK_NULL_HANDLE);
      vkDestroyShaderModule(context.device, vs, nullptr);
      if (!shadowPipeline)
        return false;
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return false;
  }
}
void shutdown() {
  vkQueueWaitIdle(context.graphics_queue);
  vkDestroyPipeline(context.device, shadowPipeline, nullptr);
  texture.destroy();
  shadow.destroy();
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
    ImGui::SetNextWindowPos(ImVec2(12.f,12.f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(412.0f, 526.0f), ImGuiCond_Always);
    initialSizeApplied = true;
  }
  ImGui::Begin(LAB == 3 ? "ЛР 3 | Текстурирование" : "ЛР 4 | Карта теней");
  if constexpr (LAB == 4) {
    ImGui::SliderFloat("Ширина области", &coverage, 2.f, 18.f, "%.1f");
    ImGui::SliderFloat("Сдвиг глубины", &bias, 0.f, .004f, "%.5f");
    ImGui::Separator();
  }

  ImGui::TextUnformatted("Камера");
  ImGui::DragFloat3("Позиция камеры", &state.cameraPosition.x, 0.03f, -10.0f,
                    10.0f, "%.2f");
  ImGui::DragFloat("Наклон (pitch)", &state.cameraRotationDegrees.x, 0.3f,
                   -89.0f, 89.0f, "%.1f°");
  ImGui::DragFloat("Поворот (yaw)", &state.cameraRotationDegrees.y, 0.3f,
                   -180.0f, 180.0f, "%.1f°");
  ImGui::DragFloat("Крен (roll)", &state.cameraRotationDegrees.z, 0.3f, -180.0f,
                   180.0f, "%.1f°");
  ImGui::SliderFloat("Угол обзора", &state.fieldOfViewDegrees, 20.0f, 100.0f,
                     "%.1f°");
  if (ImGui::Button("Сбросить камеру")) {
    state.cameraPosition = {2.4f, 1.8f, 3.2f};
    state.cameraRotationDegrees = {-24.7f, -126.9f, 0.0f};
    state.fieldOfViewDegrees = 36.0f;
  }

  ImGui::Separator();
  ImGui::TextUnformatted("Направленный источник света");
  ImGui::DragFloat3("Направление лучей", &state.lightDirection.x, 0.02f, -1.0f,
                    1.0f, "%.2f");
  ImGui::ColorEdit3("Цвет света", &state.lightColor.x);
  ImGui::SliderFloat("Интенсивность света", &state.lightIntensity, 0.0f, 5.0f,
                     "%.2f");

  ImGui::Separator();
  ImGui::TextUnformatted("Материал: модель Блинна-Фонга");
  ImGui::ColorEdit3("Альбедо", &state.albedo.x);
  ImGui::ColorEdit3("Цвет блика", &state.specularColor.x);
  ImGui::SliderFloat("Коэффициент блика", &state.shininess, 1.0f, 128.0f,
                     "%.1f");

  ImGui::Separator();
  ImGui::TextUnformatted("Рассеянный свет");
  ImGui::ColorEdit3("Цвет ambient", &state.ambientColor.x);
  ImGui::SliderFloat("Интенсивность ambient", &state.ambientIntensity, 0.0f,
                     1.0f, "%.2f");

  ImGui::End();
}

void update(double time) {
  (void)time;
  drawControlPanel();
}

void render(const graphics::internal::FrameData &fd) {
  vkResetCommandBuffer(fd.command_buffer, 0);

  const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  vkBeginCommandBuffer(fd.command_buffer, &begin);

  const float aspect = float(context.swapchain_extent.width) /
                       float(context.swapchain_extent.height);
  const float fovRadians = glm::radians(state.fieldOfViewDegrees);
  glm::mat4 projection = glm::perspective(fovRadians, aspect, 0.1f, 100.0f);
  // GLM uses an upward clip-space Y; Vulkan's viewport has a downward Y axis.
  projection[1][1] *= -1.0f;

  const float yaw = glm::radians(state.cameraRotationDegrees.y);
  const float pitch = glm::radians(state.cameraRotationDegrees.x);
  const glm::vec3 cameraForward =
      glm::normalize(glm::vec3(std::cos(pitch) * std::cos(yaw), std::sin(pitch),
                               std::cos(pitch) * std::sin(yaw)));
  const glm::mat4 roll =
      glm::rotate(glm::mat4(1.0f), glm::radians(state.cameraRotationDegrees.z),
                  cameraForward);
  const glm::vec3 cameraUp =
      glm::vec3(roll * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f));
  const glm::mat4 view = glm::lookAt(
      state.cameraPosition, state.cameraPosition + cameraForward, cameraUp);
  const glm::mat4 model(1.0f);

  glm::vec3 lightDirection = state.lightDirection;
  if (glm::dot(lightDirection, lightDirection) < 1e-8f) {
    lightDirection = {0.0f, -1.0f, 0.0f};
  } else {
    lightDirection = glm::normalize(lightDirection);
  }

  SceneUniforms uniforms{
      .modelViewProjection = projection * view * model,
      .model = model,
      .normalMatrix = glm::transpose(glm::inverse(model)),
      .cameraPosition = glm::vec4(state.cameraPosition, 1.0f),
      .lightDirection = glm::vec4(lightDirection, 0.0f),
      .lightColorIntensity = glm::vec4(state.lightColor, state.lightIntensity),
      .materialAlbedo = glm::vec4(state.albedo, 1.0f),
      .materialSpecular = glm::vec4(state.specularColor, state.shininess),
      .ambientColorIntensity =
          glm::vec4(state.ambientColor, state.ambientIntensity),
  };
  if constexpr (LAB == 4) {
    glm::vec3 up = std::abs(lightDirection.y) > .99f ? glm::vec3(0, 0, 1)
                                                     : glm::vec3(0, 1, 0);
    float r = coverage * .5f;
    auto ortho = glm::ortho(-r, r, -r, r, .1f, 30.f);
    ortho[1][1] *= -1;
    uniforms.lightVP =
        ortho * glm::lookAt(-lightDirection * 12.f, glm::vec3(0), up);
    uniforms.bias = glm::vec4(bias, 0, 0, 0);
  }
  // Две записи одного динамического UBO: пол и пирамида.
  auto floor = uniforms;
  floor.materialAlbedo = glm::vec4(.8f, .86f, 1, 1);
  floor.materialSpecular = glm::vec4(.06f, .06f, .06f, 12);
  check(vmaCopyMemoryToAllocation(context.allocator, &floor,
                                  uniformBufferAllocation, 0, sizeof(floor)));
  check(vmaCopyMemoryToAllocation(context.allocator, &uniforms,
                                  uniformBufferAllocation, stride,
                                  sizeof(uniforms)));
  auto cmd = fd.command_buffer;
  VkDeviceSize zero = 0;
  vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &zero);
  vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT16);
  auto drawScene = [&]() {
    for (uint32_t i = 0; i < 2; ++i) {
      uint32_t offset = i * stride;
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipelineLayout, 0, 1, &descriptorSet, 1, &offset);
      vkCmdDrawIndexed(cmd, i ? pyramidIndexCount : floorIndexCount, 1,
                       i ? floorIndexCount : 0, 0, 0);
    }
  };
  if constexpr (LAB == 4) {
    // Первый проход: только глубина со стороны солнца.
    const auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    transition(cmd, shadow, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, tests,
               VK_ACCESS_SHADER_READ_BIT,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
    VkRenderingAttachmentInfo depth{
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = shadow.view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil.depth = 1.f;
    VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
    info.renderArea.extent = {resolution, resolution};
    info.layerCount = 1;
    info.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &info);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    VkViewport vp{0, 0, float(resolution), float(resolution), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &info.renderArea);
    drawScene();
    vkCmdEndRendering(cmd);
    transition(cmd, shadow, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, tests,
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               VK_ACCESS_SHADER_READ_BIT);
  }
  // Основной проход со стороны камеры.
  const VkClearValue clears[2] = {
      {.color = {{0.035f, 0.05f, 0.075f, 1.0f}}},
      {.depthStencil = {.depth = 1.0f, .stencil = 0}},
  };

  const VkRenderPassBeginInfo rp = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = context.render_pass,
      .framebuffer = fd.framebuffer,
      .renderArea = {.extent = context.swapchain_extent},
      .clearValueCount = 2,
      .pClearValues = clears,
  };
  vkCmdBeginRenderPass(fd.command_buffer, &rp, VK_SUBPASS_CONTENTS_INLINE);

  vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    graphicPipeline);
  const VkViewport viewport = {
      0.0f,
      0.0f,
      float(context.swapchain_extent.width),
      float(context.swapchain_extent.height),
      0.0f,
      1.0f,
  };
  const VkRect2D scissor = {.offset = {0, 0},
                            .extent = context.swapchain_extent};
  vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
  vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

  drawScene();
  vkCmdEndRenderPass(fd.command_buffer);
  vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application


