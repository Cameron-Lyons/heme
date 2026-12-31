cmake_minimum_required(VERSION 3.18)
project(heme_native VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(HEME_BUILD_REFERENCE "Build host C++ reference HAL backend" ON)
option(HEME_BUILD_C_BINDINGS "Build embeddable C11 client library (heme_c)" ON)
option(HEME_BUILD_CPU "Build multi-threaded SIMD CPU HAL backend when sources exist" ON)
option(HEME_BUILD_OPENCL "Build OpenCL 1.2+ HAL backend when sources exist" ON)
option(HEME_BUILD_WEBGPU "Build WebGPU HAL backend when sources exist" ON)
option(HEME_BUILD_VULKAN "Build Vulkan 1.1 compute HAL backend" OFF)
option(HEME_BUILD_CUDA "Build NVIDIA CUDA + cuBLAS HAL backend" OFF)
option(HEME_BUILD_ROCM "Build AMD ROCm HIP + rocBLAS HAL backend" OFF)
option(HEME_BUILD_METAL "Build Apple Metal + MPS HAL backend (macOS only)" OFF)
option(HEME_USE_CBLAS "Link CBLAS into heme_cpu" OFF)
option(HEME_USE_NCCL "Enable NCCL multi-GPU collectives in heme_cuda" OFF)
option(HEME_USE_RCCL "Enable RCCL multi-GPU collectives in heme_rocm" OFF)
option(HEME_USE_HIPBLASLT "Enable hipBLASLt GEMM in heme_rocm" OFF)
option(HEME_WEBGPU_STATIC_LINK "Statically link libwgpu_native/libwebgpu_dawn into heme_webgpu" OFF)
option(HEME_BUILD_TESTS "Build C/C++ native test executables" ON)

include(CTest)
include(GNUInstallDirs)
find_package(Threads REQUIRED)

function(heme_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /D_CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Werror)
    endif()
endfunction()

# Always verify that Blood's C11 FFI loader (`cuda/bridge.c`) compiles cleanly on MSVC, Clang, and GCC.
add_library(heme_bridge_obj OBJECT cuda/bridge.c)
target_include_directories(heme_bridge_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
heme_apply_warnings(heme_bridge_obj)

# --- 1. Reference HAL backend (`libheme_reference.{so,dylib}` / `heme_reference.dll`) ---
if(HEME_BUILD_REFERENCE)
    add_library(heme_reference SHARED backends/tests/reference.cpp)
    target_include_directories(heme_reference PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
    )
    target_link_libraries(heme_reference PRIVATE Threads::Threads)
    heme_apply_warnings(heme_reference)
endif()

# --- 2. Embeddable C11 client API (`libheme_c.{so,dylib}` / `heme_c.dll`) ---
if(HEME_BUILD_C_BINDINGS)
    add_library(heme_c SHARED bindings/c/heme_c.c)
    target_compile_definitions(heme_c PRIVATE HEME_C_BUILD_DLL)
    target_include_directories(heme_c PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/bindings/c>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cuda>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/common>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/heme>
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(heme_c PRIVATE ${CMAKE_DL_LIBS})
    elseif(APPLE)
        target_link_libraries(heme_c PRIVATE ${CMAKE_DL_LIBS})
    endif()
    heme_apply_warnings(heme_c)

    if(HEME_BUILD_TESTS AND HEME_BUILD_REFERENCE)
        add_executable(test_heme_c bindings/c/test_heme_c.c)
        target_link_libraries(test_heme_c PRIVATE heme_c)
        if(UNIX)
            target_link_libraries(test_heme_c PRIVATE m)
        endif()
        heme_apply_warnings(test_heme_c)
        add_test(NAME heme_c_reference
            COMMAND test_heme_c $<TARGET_FILE:heme_reference>)
    endif()
endif()

# --- 3. Multi-threaded CPU HAL (`libheme_cpu.{so,dylib}` / `heme_cpu.dll`) ---
if(HEME_BUILD_CPU AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu/backend.cpp")
    add_library(heme_cpu SHARED backends/cpu/backend.cpp)
    target_include_directories(heme_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
    )
    target_link_libraries(heme_cpu PRIVATE Threads::Threads)
    if(UNIX)
        target_link_libraries(heme_cpu PRIVATE ${CMAKE_DL_LIBS})
        if(NOT APPLE)
            target_link_libraries(heme_cpu PRIVATE rt)
        endif()
    endif()
    if(HEME_USE_CBLAS)
        target_compile_definitions(heme_cpu PRIVATE HEME_USE_CBLAS)
        target_link_libraries(heme_cpu PRIVATE cblas)
    endif()
    heme_apply_warnings(heme_cpu)

    if(HEME_BUILD_TESTS)
        add_executable(abi_v4_test backends/tests/abi_v4.cpp)
        target_link_libraries(abi_v4_test PRIVATE Threads::Threads)
        if(UNIX)
            target_link_libraries(abi_v4_test PRIVATE ${CMAKE_DL_LIBS})
        endif()
        heme_apply_warnings(abi_v4_test)
        add_test(NAME heme_cpu_backend
            COMMAND abi_v4_test $<TARGET_FILE:heme_cpu>)
        if(HEME_BUILD_REFERENCE)
            add_test(NAME heme_reference_abi_v4
                COMMAND abi_v4_test $<TARGET_FILE:heme_reference>)
        endif()
    endif()
endif()

# --- 4. OpenCL 1.2+ HAL (`libheme_opencl.{so,dylib}` / `heme_opencl.dll`) ---
if(HEME_BUILD_OPENCL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/opencl/backend.cpp")
    add_library(heme_opencl SHARED backends/opencl/backend.cpp)
    target_include_directories(heme_opencl PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/opencl
    )
    target_link_libraries(heme_opencl PRIVATE Threads::Threads)
    if(UNIX)
        target_link_libraries(heme_opencl PRIVATE ${CMAKE_DL_LIBS})
    endif()
    heme_apply_warnings(heme_opencl)
endif()

# --- 5. WebGPU HAL (`libheme_webgpu.{so,dylib}` / `heme_webgpu.dll`) ---
if(HEME_BUILD_WEBGPU AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/backends/webgpu/backend.cpp")
    add_library(heme_webgpu SHARED backends/webgpu/backend.cpp)
    target_include_directories(heme_webgpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/webgpu
    )
    target_link_libraries(heme_webgpu PRIVATE Threads::Threads)
    if(UNIX)
        target_link_libraries(heme_webgpu PRIVATE ${CMAKE_DL_LIBS})
    endif()
    if(HEME_WEBGPU_STATIC_LINK)
        target_compile_definitions(heme_webgpu PRIVATE HEME_WEBGPU_STATIC_LINK)
        target_link_libraries(heme_webgpu PRIVATE wgpu_native)
    endif()
    heme_apply_warnings(heme_webgpu)
endif()

# --- 6. Vulkan 1.1 Compute HAL (`libheme_vulkan.{so,dylib}` / `heme_vulkan.dll`) ---
if(HEME_BUILD_VULKAN)
    find_package(Vulkan REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    find_program(GLSLC_EXECUTABLE glslc REQUIRED)
    file(GLOB HEME_VULKAN_SHADERS "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/shaders/*")
    set(HEME_VULKAN_SHADERS_INC "${CMAKE_CURRENT_BINARY_DIR}/vulkan_shaders.inc")
    add_custom_command(
        OUTPUT "${HEME_VULKAN_SHADERS_INC}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compile_vulkan.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan/shaders"
            "${HEME_VULKAN_SHADERS_INC}"
            "${GLSLC_EXECUTABLE}"
        DEPENDS ${HEME_VULKAN_SHADERS} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compile_vulkan.py"
        COMMENT "Compiling Vulkan GLSL compute shaders to SPIR-V"
    )
    add_library(heme_vulkan SHARED backends/vulkan/backend.cpp "${HEME_VULKAN_SHADERS_INC}")
    target_include_directories(heme_vulkan PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/vulkan
    )
    target_link_libraries(heme_vulkan PRIVATE Vulkan::Vulkan Threads::Threads)
    heme_apply_warnings(heme_vulkan)
endif()

# --- 7. NVIDIA CUDA HAL (`libheme_cuda.{so,dll}`) ---
if(HEME_BUILD_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(heme_cuda SHARED backends/cuda/backend.cu)
    set_target_properties(heme_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(heme_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda
    )
    target_link_libraries(heme_cuda PRIVATE CUDA::cublas CUDA::cublasLt)
    if(HEME_USE_NCCL)
        target_compile_definitions(heme_cuda PRIVATE HEME_USE_NCCL)
        target_link_libraries(heme_cuda PRIVATE nccl)
    endif()
endif()

# --- 8. AMD ROCm HIP HAL (`libheme_rocm.so`) ---
if(HEME_BUILD_ROCM)
    enable_language(HIP)
    find_package(rocblas REQUIRED)
    add_library(heme_rocm SHARED backends/rocm/backend.hip)
    set_source_files_properties(backends/rocm/backend.hip PROPERTIES LANGUAGE HIP)
    target_include_directories(heme_rocm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocm
    )
    target_link_libraries(heme_rocm PRIVATE roc::rocblas)
    if(HEME_USE_RCCL)
        target_compile_definitions(heme_rocm PRIVATE HEME_USE_RCCL)
        target_link_libraries(heme_rocm PRIVATE rccl)
    endif()
    if(HEME_USE_HIPBLASLT)
        target_compile_definitions(heme_rocm PRIVATE HEME_USE_HIPBLASLT)
        target_link_libraries(heme_rocm PRIVATE hipblaslt)
    endif()
endif()

# --- 9. Apple Metal + MPS HAL (`libheme_metal.dylib`, macOS) ---
if(HEME_BUILD_METAL AND APPLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(HEME_METAL_INC "${CMAKE_CURRENT_BINARY_DIR}/metal_kernels.inc")
    add_custom_command(
        OUTPUT "${HEME_METAL_INC}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_metal.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/kernels.metal"
            "${HEME_METAL_INC}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/kernels.metal"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_metal.py"
        COMMENT "Embedding Metal shader source"
    )
    add_library(heme_metal SHARED backends/metal/backend.mm "${HEME_METAL_INC}")
    target_include_directories(heme_metal PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
    )
    target_compile_options(heme_metal PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    target_link_libraries(heme_metal PRIVATE
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
    )
endif()

# --- Host C++ unit tests & standalone ABI v4 fuzzer ---
if(HEME_BUILD_TESTS)
    add_executable(gemm_test backends/tests/gemm.cpp)
    target_include_directories(gemm_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda
    )
    heme_apply_warnings(gemm_test)
    add_test(NAME gemm_test COMMAND gemm_test)

    if(UNIX)
        add_executable(ipc_process_test backends/tests/ipc_process.cpp)
        target_link_libraries(ipc_process_test PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        if(NOT APPLE)
            target_link_libraries(ipc_process_test PRIVATE rt)
        endif()
        heme_apply_warnings(ipc_process_test)
        add_test(NAME ipc_process_region COMMAND ipc_process_test)
        if(TARGET heme_cpu)
            add_test(NAME ipc_process_cpu COMMAND ipc_process_test $<TARGET_FILE:heme_cpu>)
        endif()
        if(TARGET heme_metal)
            add_test(NAME ipc_process_metal COMMAND ipc_process_test $<TARGET_FILE:heme_metal>)
        endif()
    endif()

    if(HEME_BUILD_REFERENCE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fuzz/fuzz_abi_v4.cpp")
        add_executable(fuzz_abi_v4 fuzz/fuzz_abi_v4.cpp)
        target_compile_definitions(fuzz_abi_v4 PRIVATE HEME_FUZZ_STANDALONE)
        target_include_directories(fuzz_abi_v4 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/cuda
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/common
        )
        if(UNIX)
            target_link_libraries(fuzz_abi_v4 PRIVATE ${CMAKE_DL_LIBS})
        endif()
        heme_apply_warnings(fuzz_abi_v4)
        add_test(NAME fuzz_abi_v4
            COMMAND fuzz_abi_v4 $<TARGET_FILE:heme_reference>)
    endif()
endif()

# --- Install headers and libraries ---
install(FILES
    cuda/api.h
    backends/common/dlpack.h
    bindings/c/heme_c.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/heme
)
if(TARGET heme_c)
    install(TARGETS heme_c
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()
if(TARGET heme_reference)
    install(TARGETS heme_reference
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()
