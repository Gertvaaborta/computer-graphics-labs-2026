cmake_minimum_required(VERSION 3.20)
include(FetchContent)

project(vulkan-starter-app LANGUAGES C CXX)

FetchContent_Declare(
	glfw
	GIT_REPOSITORY https://github.com/glfw/glfw.git
	GIT_TAG 3.5.1
)

FetchContent_Declare(
	vk-bootstrap
	GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
	GIT_TAG v1.4.321
)

FetchContent_Declare(
	VulkanMemoryAllocator
	GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
	GIT_TAG v3.4.0
)

FetchContent_Declare(
	imgui
	GIT_REPOSITORY https://github.com/ocornut/imgui.git
	GIT_TAG v1.92.9
)

FetchContent_Declare(
	glm
	GIT_REPOSITORY https://github.com/g-truc/glm.git
	GIT_TAG 1.0.3
)

find_package(Vulkan REQUIRED)

set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)

FetchContent_MakeAvailable(
	glfw
	vk-bootstrap
	VulkanMemoryAllocator
	imgui
	glm
)


add_library(ui STATIC
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp)
target_include_directories(ui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(ui PUBLIC glfw Vulkan::Vulkan vk-bootstrap::vk-bootstrap GPUOpen::VulkanMemoryAllocator glm)
find_program(GLSLC glslc REQUIRED)
foreach(shader pyramid.vert pyramid.frag shadow.vert lit.frag)
    set(flags)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}")
    if(shader STREQUAL "lit.frag")
        set(src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pyramid.frag")
        set(flags -DSHADOWS=1)
    endif()
    set(out "${CMAKE_CURRENT_BINARY_DIR}/bin/shaders/${shader}.spv")
    add_custom_command(OUTPUT "${out}" COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/bin/shaders"
        COMMAND "${GLSLC}" ${flags} "${src}" -o "${out}" DEPENDS "${src}" VERBATIM)
    list(APPEND binaries "${out}")
endforeach()
add_custom_target(shaders ALL DEPENDS ${binaries})
foreach(n 3 4)
    add_executable(Lab${n} source/main.cpp source/graphics_internal.cpp source/application.cpp)
    target_compile_features(Lab${n} PRIVATE cxx_std_20)
    target_compile_options(Lab${n} PRIVATE /utf-8 /EHsc)
    target_compile_definitions(Lab${n} PRIVATE LAB=${n} NOMINMAX GLM_FORCE_DEPTH_ZERO_TO_ONE _USE_MATH_DEFINES)
    target_link_libraries(Lab${n} PRIVATE ui)
    add_dependencies(Lab${n} shaders)
    set_target_properties(Lab${n} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/bin>")
    add_custom_command(TARGET Lab${n} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/textures" "$<TARGET_FILE_DIR:Lab${n}>/textures")
endforeach()
