cmake_minimum_required(VERSION 3.20)
project(numkit_value VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Google Highway SIMD acceleration" ON)
option(NUMKIT_WITH_THREADS "Enable multi-threaded parallel execution" ON)
option(NUMKIT_BUILD_TESTS "Build GoogleTest suite" OFF)
option(NUMKIT_VALUE_BUILD_TESTS "Build C-ABI GoogleTest suite for numkit/value" ${NUMKIT_BUILD_TESTS})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
    if(NOT TARGET keel::keel)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
            foreach(_keel_cand
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/keel"
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/keel"
                "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel"
            )
                if(EXISTS "${_keel_cand}/CMakeLists.txt")
                    set(FETCHCONTENT_SOURCE_DIR_KEEL "${_keel_cand}" CACHE PATH "")
                    break()
                endif()
            endforeach()
        endif()
        include(FetchContent)
        set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(KEEL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            keel
            GIT_REPOSITORY https://github.com/keelcpp/keel.git
            GIT_TAG        9fca13f46feece480aee6e5325fdb56726d644b5
        )
        FetchContent_MakeAvailable(keel)
    endif()
endif()

if(NOT TARGET keel::vmath)
    find_package(keel_vmath QUIET CONFIG)
    if(TARGET keel::keel_vmath AND NOT TARGET keel::vmath)
        add_library(keel::vmath ALIAS keel::keel_vmath)
    endif()
endif()
if(NOT TARGET keel::vmath)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_VMATH)
        foreach(_vmath_cand
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/vmath"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/vmath"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/vmath"
        )
            if(EXISTS "${_vmath_cand}/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_KEEL_VMATH "${_vmath_cand}" CACHE PATH "Local keel_vmath checkout")
                break()
            endif()
        endforeach()
    endif()
    include(FetchContent)
    set(KEEL_VMATH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(KEEL_VMATH_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
    set(KEEL_VMATH_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel_vmath
        GIT_REPOSITORY https://github.com/keelcpp/vmath.git
        GIT_TAG        a6891835dc253b6fab9368fa8db8f1fa2d3313b4
    )
    FetchContent_MakeAvailable(keel_vmath)
endif()

if(NOT TARGET keel::sparse)
    find_package(keel_sparse QUIET CONFIG)
    if(TARGET keel::keel_sparse AND NOT TARGET keel::sparse)
        add_library(keel::sparse ALIAS keel::keel_sparse)
    endif()
endif()
if(NOT TARGET keel::sparse)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_SPARSE)
        foreach(_sparse_cand
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/sparse"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/sparse"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/sparse"
        )
            if(EXISTS "${_sparse_cand}/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_KEEL_SPARSE "${_sparse_cand}" CACHE PATH "Local keel_sparse checkout")
                break()
            endif()
        endforeach()
    endif()
    include(FetchContent)
    set(KEEL_SPARSE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel_sparse
        GIT_REPOSITORY https://github.com/keelcpp/sparse.git
        GIT_TAG        a0539a6c5f2d9f95f91c1fb3bef023667d0fb8cf
    )
    FetchContent_MakeAvailable(keel_sparse)
endif()

add_library(numkit_value STATIC
    src/arg_parser.cpp
    src/argcheck.cpp
    src/argcheck_scalars.cpp
    src/casts_text.cpp
    src/cell_struct.cpp
    src/colon.cpp
    src/concat.cpp
    src/containers.cpp
    src/data_buffer.cpp
    src/datatypes_casts.cpp
    src/datatypes_equal.cpp
    src/datatypes_limits.cpp
    src/datatypes_predicates.cpp
    src/dictionary_map.cpp
    src/dims.cpp
    src/heap_object.cpp
    src/index_get.cpp
    src/index_mask.cpp
    src/index_set.cpp
    src/index_set_nd.cpp
    src/marshal.cpp
    src/object.cpp
    src/permute.cpp
    src/printf.cpp
    src/scanf.cpp
    src/shape.cpp
    src/sparse.cpp
    src/sparse_graph.cpp
    src/sparse_index.cpp
    src/sparse_linalg.cpp
    src/sparse_ops.cpp
    src/sparse_reduce.cpp
    src/structs.cpp
    src/tensor_construct.cpp
    src/tensor_find.cpp
    src/tensor_issorted.cpp
    src/tensor_pad.cpp
    src/tensor_shape.cpp
    src/tensor_sort.cpp
    src/tensor_sortrows.cpp
    src/tensor_sparse.cpp
    src/tensor_tile_flip.cpp
    src/tensor_topkrows.cpp
    src/text_format.cpp
    src/validate.cpp
    src/value_access.cpp
    src/value_core.cpp
    src/value_type.cpp
)

add_library(numkit::value ALIAS numkit_value)

target_include_directories(numkit_value PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(numkit_value PUBLIC keel::keel keel::vmath keel::sparse)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_value PUBLIC NUMKIT_WITH_SIMD=1)
endif()

if(NUMKIT_WITH_THREADS)
    find_package(Threads REQUIRED)
    target_compile_definitions(numkit_value PUBLIC NUMKIT_WITH_THREADS=1)
    target_link_libraries(numkit_value PUBLIC Threads::Threads)
endif()

if(EMSCRIPTEN)
    target_compile_options(numkit_value PRIVATE -fexceptions)
endif()

if(COMMAND keel_enforce_guidelines)
    set(_NK_VALUE_GUIDELINE_DEFS "")
    if(MSVC)
        set(_NK_VALUE_GUIDELINE_DEFS COMPILE_DEFINITIONS "__EXCEPTIONS=1")
    endif()
    keel_enforce_guidelines(numkit_value
        SCOPE ALL
        BAN_RAW_INTS ALL
        ALLOW_STDEXCEPT OFF
        ALLOW_STDEXCEPT_IN_HEADERS OFF
        HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
        ALLOWED_ANGLE_PREFIXES "numkit/"
        EXCLUDE_FILES "c_api\\.h$" "c_api\\.cpp$"
        STANDALONE_HEADERS ${NUMKIT_VALUE_BUILD_TESTS}
        ${_NK_VALUE_GUIDELINE_DEFS}
        WARNINGS OFF
    )
endif()

if(NOT EMSCRIPTEN)
    # Shared C-ABI library owning `numkit_val*` allocations across all modules
    add_library(numkit_value_c SHARED
        src/c_api.cpp
    )
    add_library(numkit::value_c ALIAS numkit_value_c)

    target_compile_definitions(numkit_value_c PRIVATE NUMKIT_VALUE_C_BUILD=1)
    target_link_libraries(numkit_value_c PUBLIC numkit_value)

    if(MSVC)
        target_compile_options(numkit_value_c PRIVATE /W4 /MP /bigobj)
    else()
        target_compile_options(numkit_value_c PRIVATE -Wall -Wextra -fPIC)
    endif()
endif()

# Installation rules
include(GNUInstallDirs)
install(TARGETS numkit_value
    EXPORT numkit_value_targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT sdk
)
if(TARGET numkit_value_c)
    install(TARGETS numkit_value_c
        EXPORT numkit_value_targets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime NAMELINK_COMPONENT sdk
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk
    )
endif()

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT sdk
)

if(NUMKIT_VALUE_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_value_test
        tests/arg_parser_test.cpp
        tests/datatypes_test.cpp
        tests/shape_ops_test.cpp
        tests/tensor_ops_test.cpp
        tests/text_format_test.cpp
        tests/value_architecture_test.cpp
    )
    target_link_libraries(numkit_value_test PRIVATE numkit_value GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_value_test PRIVATE /W4 /MP /bigobj)
    else()
        target_compile_options(numkit_value_test PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME numkit_value_test COMMAND numkit_value_test)

    add_executable(numkit_value_c_test
        tests/c_api/value_c_api.cpp
    )
    target_link_libraries(numkit_value_c_test PRIVATE numkit_value_c GTest::gtest_main)
    add_test(NAME numkit_value_c_test COMMAND numkit_value_c_test)
endif()
