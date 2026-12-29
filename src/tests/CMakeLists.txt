find_package(OpenMP REQUIRED COMPONENTS CXX)

function(add_init_test name source label)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ../generic)
    target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES
        LABELS ${label}
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
    )
endfunction()

# Compile the native fill with the same seed override as the host templates.
add_init_test(host_init host_init.cpp host)
target_compile_definitions(host_init PRIVATE MBLAS_TEST_SEED)
target_sources(host_init PRIVATE
    ../generic/generic_init.cpp
    ../generic/mblas_data_type.cpp
    ../generic/mblas_compute_type.cpp
)

if(WITH_HIP)
    list(PREPEND CMAKE_PREFIX_PATH "${ROCM_ROOT}")
    find_package(hip REQUIRED)
    add_init_test(hip_init gpu_init.cpp gpu)
    target_compile_definitions(hip_init PRIVATE MBLAS_TEST_HIP)
    target_link_libraries(hip_init PRIVATE mblasgeneric hip::host)
    set_tests_properties(hip_init PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_init_test(cuda_init gpu_init.cpp gpu)
    target_link_libraries(cuda_init PRIVATE mblasgeneric CUDA::cudart)
    set_tests_properties(cuda_init PROPERTIES SKIP_RETURN_CODE 77)
endif()
