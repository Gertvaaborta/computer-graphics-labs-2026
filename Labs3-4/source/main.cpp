#include <cstdint>

#include <iostream>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>
#include <imgui.h>

#include "application.hpp"
#include "graphics_internal.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr const char *default_window_title =
    LAB == 3 ? "CG 03 | Texture mapping" : "CG 04 | Shadow mapping";

GLFWwindow *glfw_window;

bool loadUiFont() {
  static constexpr const char *fontPath = "C:/Windows/Fonts/segoeui.ttf";
  static constexpr float fontSize = 16.0f;

  ImFontConfig fontConfig{};
  fontConfig.OversampleH = 2;
  fontConfig.OversampleV = 1;

  ImFont *font =
      ImGui::GetIO().Fonts->AddFontFromFileTTF(fontPath, fontSize, &fontConfig);

  if (font == nullptr) {
    std::cerr << "Failed to load font: " << fontPath << '\n';
    return false;
  }

  return true;
}

} // namespace

#include <filesystem>
#include <windows.h>
int main(int argc, char **argv) {
  wchar_t path[32768];
  GetModuleFileNameW(nullptr, path, 32768);
  std::filesystem::current_path(std::filesystem::path(path).parent_path());
  const bool test = argc > 1 && std::string(argv[1]) == "--test";
  int frames = 0;
  if (test)
    glfwInitHint(GLFW_JOYSTICK_HAT_BUTTONS, GLFW_FALSE);
  int status = EXIT_SUCCESS;

  if (!glfwInit()) {
    std::cerr << "Failed to initialize GLFW\n";
    return EXIT_FAILURE;
  }

  if (test)
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

  glfw_window = glfwCreateWindow(default_window_width, default_window_height,
                                 default_window_title, nullptr, nullptr);
  if (glfw_window == nullptr) {
    status = EXIT_FAILURE;
    goto err_null_window;
  }

  glfwSetFramebufferSizeCallback(glfw_window,
                                 [](GLFWwindow *, int width, int height) {
                                   if (width == 0 || height == 0) {
                                     return;
                                   }

                                   graphics::internal::resize(width, height);
                                 });

  application::attachWindow(glfw_window);

  if (ImGui::CreateContext() == nullptr) {
    std::cerr << "Failed to create ImGUI context\n";
    status = EXIT_FAILURE;
    goto err_imgui_init;
  }

  if (!loadUiFont()) {
    std::cerr << "Failed to load font, Cyrillic text may be unavailable\n";
  }

  if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
    std::cerr
        << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
    status = EXIT_FAILURE;
    goto err_imgui_glfw_init;
  }

  if (!graphics::internal::initialize(glfw_window)) {
    std::cerr << "Failed to initialize graphics\n";
    status = EXIT_FAILURE;
    goto err_graphics_init;
  }

  if (!application::initialize()) {
    std::cerr << "Failed to initialize application\n";
    status = EXIT_FAILURE;
    goto err_application_init;
  }

  while (!glfwWindowShouldClose(glfw_window)) {
    const double time = glfwGetTime();

    glfwPollEvents();
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();

    ImGui::NewFrame();
    application::update(time);
    ImGui::Render();

    graphics::internal::FrameData fd = graphics::internal::prepare();
    application::render(fd);
    graphics::internal::submitAndPresent();
    if (test && ++frames == 12)
      break;
  }

  application::shutdown();
err_application_init:
  graphics::internal::shutdown();
err_graphics_init:
  ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
  ImGui::DestroyContext();
err_imgui_init:
  glfwDestroyWindow(glfw_window);
err_null_window:
  glfwTerminate();

  return status;
}