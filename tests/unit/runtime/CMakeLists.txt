# WS-G M3: Engine on the tiny model (shares tests/unit/models/tiny_golden.h).
# With a GPU adapter built, the binary also runs VulkanEngine.* (BI-6 below), so it takes the GPU
# lock: without it those cases ran beside other GPU tests under ctest -j (Q-0086, 2026-12-10).
set(_runtime_gpu)
if(TARGET halo_backend_hip_adapter OR TARGET halo_backend_vulkan)
  set(_runtime_gpu GPU)
endif()
halo_add_test(test_runtime ${_runtime_gpu}
  SOURCES test_engine.cpp test_engine_faults.cpp test_engine_split_mtp.cpp
  LIBS halo_runtime)
# BI-6: engine-over-GPU-backend tests. halo_runtime PUBLIC-links the adapters when they are
# built (src/runtime/CMakeLists.txt); the defines only gate the test cases' extra includes.
if(TARGET halo_backend_hip_adapter)
  target_compile_definitions(test_runtime PRIVATE HALO_TEST_HIP=1)
endif()
if(TARGET halo_backend_vulkan)
  target_compile_definitions(test_runtime PRIVATE HALO_TEST_VULKAN=1)
endif()
