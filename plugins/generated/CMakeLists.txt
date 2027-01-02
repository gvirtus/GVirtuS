# Wrappers generated from the headers of the selected CUDA toolkit.
#
#   GVIRTUS_CUDA_ROOT      toolkit to use (default: CUDA_HOME, nvcc, /usr/local/cuda, /usr)
#   GVIRTUS_CUDA_INCLUDE   its header directory, if it is somewhere else
#   GVIRTUS_CUDNN_ROOT     cuDNN, when it is not installed inside the toolkit
#   GVIRTUS_FRONTEND_ONLY  client machine without the CUDA libraries: only headers
#                          are needed, plus GVIRTUS_CUDA_EXPORTS, a directory with
#                          the *.exports files installed by a complete build
find_program(GVIRTUS_PYTHON NAMES python3 python REQUIRED)

if(NOT GVIRTUS_CUDA_ROOT)
    find_program(GVIRTUS_NVCC nvcc HINTS $ENV{CUDA_HOME}/bin /usr/local/cuda/bin)
    if(DEFINED ENV{CUDA_HOME})
        set(GVIRTUS_CUDA_ROOT $ENV{CUDA_HOME})
    elseif(GVIRTUS_NVCC)
        get_filename_component(_nvcc ${GVIRTUS_NVCC} REALPATH)
        get_filename_component(_nvcc ${_nvcc} DIRECTORY)
        get_filename_component(GVIRTUS_CUDA_ROOT ${_nvcc} DIRECTORY)
    endif()
endif()
find_path(GVIRTUS_CUDA_INCLUDE cuda_runtime_api.h
        HINTS ${GVIRTUS_CUDA_ROOT}/include ${GVIRTUS_CUDA_ROOT}/targets/x86_64-linux/include
              ${GVIRTUS_CUDA_ROOT}/targets/aarch64-linux/include /usr/include)
if(NOT GVIRTUS_CUDA_INCLUDE)
    message(FATAL_ERROR "cuda_runtime_api.h not found: set GVIRTUS_CUDA_ROOT, or GVIRTUS_BUILD_CUDA_PLUGINS=OFF")
endif()
file(STRINGS ${GVIRTUS_CUDA_INCLUDE}/cuda_runtime_api.h _version REGEX "#define CUDART_VERSION +[0-9]+")
string(REGEX REPLACE ".* ([0-9]+)$" "\\1" GVIRTUS_CUDART_VERSION "${_version}")
message(STATUS "CUDA ${GVIRTUS_CUDART_VERSION} headers: ${GVIRTUS_CUDA_INCLUDE}")

set(_out ${CMAKE_CURRENT_BINARY_DIR}/wrappers)
set(_over ${CMAKE_CURRENT_SOURCE_DIR}/overrides)
set(_tool ${PROJECT_SOURCE_DIR}/tools/wrapper-generator)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_tool}/generate.py ${_tool}/rules.py
             ${_tool}/extents.py ${_tool}/sparse.py)
file(GLOB _overrides CONFIGURE_DEPENDS ${_over}/*)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_overrides})

set(_library_hints ${GVIRTUS_CUDA_ROOT}/lib64 ${GVIRTUS_CUDA_ROOT}/lib ${GVIRTUS_CUDA_ROOT}/targets/x86_64-linux/lib
        ${GVIRTUS_CUDA_ROOT}/targets/aarch64-linux/lib ${GVIRTUS_CUDNN_ROOT}/lib ${GVIRTUS_CUDNN_ROOT}/lib64)

# Where the driver is not installed, as on a login or build node, the toolkit has a
# stub to link with. It must never be found at run time.
macro(gvirtus_find_library variable)
    find_library(${variable} NAMES ${ARGN} HINTS ${_library_hints})
    if(NOT ${variable})
        find_library(${variable} NAMES ${ARGN} HINTS ${GVIRTUS_CUDA_ROOT}/lib64/stubs NO_DEFAULT_PATH)
    endif()
endmacro()

# gvirtus_wrap(name RULES set HEADERS ... [OUTPUT library name] [DEFINES ...] [FILES library names] [INCLUDES ...])
function(gvirtus_wrap name)
    cmake_parse_arguments(W "" "RULES;OUTPUT" "HEADERS;DEFINES;FILES;INCLUDES;FIRST" ${ARGN})
    if(NOT W_RULES)
        set(W_RULES ${name})
    endif()
    if(NOT W_OUTPUT)
        set(W_OUTPUT ${name})
    endif()
    if(NOT W_FILES)
        set(W_FILES lib${name}.so)
    endif()
    list(GET W_HEADERS 0 _first)
    unset(GVIRTUS_HEADER_${name} CACHE)  # the toolkit may have changed
    find_path(GVIRTUS_HEADER_${name} ${_first} HINTS ${W_FIRST} ${GVIRTUS_CUDA_INCLUDE} ${W_INCLUDES} NO_DEFAULT_PATH)
    set(_source)
    if(GVIRTUS_FRONTEND_ONLY)
        if(EXISTS ${GVIRTUS_CUDA_EXPORTS}/${name}.exports)
            set(_source --exports ${GVIRTUS_CUDA_EXPORTS}/${name}.exports)
        endif()
    else()
        gvirtus_find_library(GVIRTUS_LIBRARY_${name} ${W_FILES})
        if(GVIRTUS_LIBRARY_${name})
            get_filename_component(_real ${GVIRTUS_LIBRARY_${name}} REALPATH)
            set(_source --library-file ${_real})
        endif()
    endif()
    if(NOT GVIRTUS_HEADER_${name} OR NOT _source)
        message(STATUS "Wrapper ${name}: skipped, headers or library not available")
        return()
    endif()

    set(_includes ${GVIRTUS_HEADER_${name}} ${GVIRTUS_CUDA_INCLUDE} ${GVIRTUS_CUDA_INCLUDE}/cccl ${_over})
    set(_arguments)
    foreach(_h ${W_HEADERS})
        if(EXISTS ${GVIRTUS_HEADER_${name}}/${_h} OR EXISTS ${_over}/${_h})
            list(APPEND _arguments --header ${_h})
        endif()
    endforeach()
    foreach(_i ${_includes})
        list(APPEND _arguments --include ${_i})
    endforeach()
    foreach(_d ${W_DEFINES})
        list(APPEND _arguments --define ${_d})
    endforeach()
    execute_process(
            COMMAND ${GVIRTUS_PYTHON} ${_tool}/generate.py --library ${name} --rules ${W_RULES} ${_arguments} ${_source}
                    --compiler ${CMAKE_CXX_COMPILER} --output ${_out}
                    --frontend-override ${_over}/${name}_frontend.cpp ${_over}/${name}_frontend_graphs.cpp
                    --backend-override ${_over}/${name}_backend.cpp
            RESULT_VARIABLE _result OUTPUT_VARIABLE _text ERROR_VARIABLE _error OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "Wrapper ${name}: ${_text}\n${_error}")
    endif()
    message(STATUS "Wrapper ${_text}")
    file(READ ${_out}/${name}.soname _soname)

    # Client library: same name, SONAME and symbol versions as the original one,
    # in a directory of its own so that it is only found on purpose.
    file(GLOB _sources ${_out}/${name}_frontend_*.cpp)
    foreach(_file ${name}_frontend.cpp ${name}_frontend_graphs.cpp)
        if(EXISTS ${_over}/${_file})
            list(APPEND _sources ${_over}/${_file})
        endif()
    endforeach()
    if(name MATCHES "^(cudart|cuda)$" AND NOT APPLE)
        # Replacements of C library functions. They must be in a library the program
        # links directly, or it would find those of the system first, and without a
        # version, to stand for any version: so they are neither listed nor local.
        list(APPEND _sources ${PROJECT_SOURCE_DIR}/src/frontend/SystemCalls.cpp)
        file(READ ${_out}/${name}.map _map)
        string(REPLACE "local: *;" "local: _Z*;" _map "${_map}")
        file(WRITE ${_out}/${name}.map "${_map}")
    endif()
    add_library(gvirtus-client-${name} SHARED ${_sources})
    target_include_directories(gvirtus-client-${name} PRIVATE ${_includes} ${_out})
    target_compile_definitions(gvirtus-client-${name} PRIVATE ${W_DEFINES})
    target_compile_options(gvirtus-client-${name} PRIVATE -w)
    target_link_libraries(gvirtus-client-${name} PRIVATE gvirtus-frontend)
    set_target_properties(gvirtus-client-${name} PROPERTIES OUTPUT_NAME ${W_OUTPUT}
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/frontend)
    if(APPLE)
        set_target_properties(gvirtus-client-${name} PROPERTIES INSTALL_RPATH "@loader_path/..")
    else()
        string(REGEX REPLACE "^lib.*\\.so" ".so" _suffix ${_soname})
        set_target_properties(gvirtus-client-${name} PROPERTIES SUFFIX ${_suffix} NO_SONAME ON INSTALL_RPATH "$ORIGIN/..")
        target_link_options(gvirtus-client-${name} PRIVATE -Wl,-soname,${_soname}
                -Wl,--version-script,${_out}/${name}.map -Wl,-Bsymbolic)
        install(CODE "file(MAKE_DIRECTORY ${GVIRTUS_HOME}/lib/frontend)")
        install(CODE "execute_process(COMMAND ${CMAKE_COMMAND} -E create_symlink ${_soname} ${GVIRTUS_HOME}/lib/frontend/lib${W_OUTPUT}.so)")
    endif()
    install(TARGETS gvirtus-client-${name} DESTINATION ${GVIRTUS_HOME}/lib/frontend)
    install(FILES ${_out}/${name}.exports ${_out}/${name}.coverage.json DESTINATION ${GVIRTUS_HOME}/share/gvirtus)

    if(GVIRTUS_FRONTEND_ONLY)
        return()
    endif()
    file(GLOB _sources ${_out}/${name}_backend_*.cpp)
    list(APPEND _sources ${_out}/${name}_plugin.cpp)
    foreach(_file ${name}_backend.cpp ${name}_backend_graphs.cpp ${name}_backend_copies.cpp)
        if(EXISTS ${_over}/${_file})
            list(APPEND _sources ${_over}/${_file})
        endif()
    endforeach()
    add_library(gvirtus-plugin-${name} SHARED ${_sources})
    target_include_directories(gvirtus-plugin-${name} PRIVATE ${_includes} ${_out})
    target_compile_definitions(gvirtus-plugin-${name} PRIVATE ${W_DEFINES})
    target_compile_options(gvirtus-plugin-${name} PRIVATE -w)
    get_filename_component(_directory ${GVIRTUS_LIBRARY_${name}} DIRECTORY)
    target_link_libraries(gvirtus-plugin-${name} PRIVATE gvirtus-communicators ${LIBLOG4CPLUS} ${GVIRTUS_LIBRARY_${name}}
            ${CMAKE_DL_LIBS})
    if(name STREQUAL "cudart")
        gvirtus_find_library(GVIRTUS_LIBRARY_cuda libcuda.so libcuda.so.1)
        target_link_libraries(gvirtus-plugin-cudart PRIVATE ${GVIRTUS_LIBRARY_cuda})
    endif()
    if(name STREQUAL "nvjpeg")  # the batched decoder waits for the stream
        target_link_libraries(gvirtus-plugin-nvjpeg PRIVATE ${GVIRTUS_LIBRARY_cudart})
    endif()
    if(NOT APPLE)  # otherwise a missing library is only noticed by the first call, which ends the session
        target_link_options(gvirtus-plugin-${name} PRIVATE -Wl,--no-undefined)
    endif()
    # RPATH, not RUNPATH: the backend must never load a client library by mistake,
    # whatever LD_LIBRARY_PATH says.
    target_link_options(gvirtus-plugin-${name} PRIVATE -Wl,--disable-new-dtags)
    if(_directory MATCHES "/stubs$")
        set(_directory)
    endif()
    set_target_properties(gvirtus-plugin-${name} PROPERTIES INSTALL_RPATH "$ORIGIN;${_directory}")
    install(TARGETS gvirtus-plugin-${name} DESTINATION ${GVIRTUS_HOME}/lib)
endfunction()

# Libraries of the client only, over those above: gvirtus_client(name soname map source headers libraries...)
function(gvirtus_client name soname map source headers)
    add_library(gvirtus-client-${name} SHARED ${source})
    target_include_directories(gvirtus-client-${name} PRIVATE ${headers} ${GVIRTUS_CUDA_INCLUDE})
    target_link_libraries(gvirtus-client-${name} PRIVATE ${ARGN} gvirtus-frontend ${CMAKE_DL_LIBS})
    set_target_properties(gvirtus-client-${name} PROPERTIES OUTPUT_NAME ${name}
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/frontend)
    if(APPLE)
        set_target_properties(gvirtus-client-${name} PROPERTIES INSTALL_RPATH "@loader_path;@loader_path/..")
    else()
        string(REGEX REPLACE "^lib.*\\.so" ".so" _suffix ${soname})
        file(WRITE ${_out}/${name}.map "${soname} {\n  global:\n    ${map}\n  local: *;\n};\n")
        set_target_properties(gvirtus-client-${name} PROPERTIES SUFFIX ${_suffix} NO_SONAME ON
                INSTALL_RPATH "$ORIGIN:$ORIGIN/..")
        target_link_options(gvirtus-client-${name} PRIVATE -Wl,-soname,${soname}
                -Wl,--version-script,${_out}/${name}.map -Wl,-Bsymbolic)
        install(CODE "execute_process(COMMAND ${CMAKE_COMMAND} -E create_symlink ${soname} ${GVIRTUS_HOME}/lib/frontend/lib${name}.so)")
    endif()
    install(TARGETS gvirtus-client-${name} DESTINATION ${GVIRTUS_HOME}/lib/frontend)
endfunction()

gvirtus_wrap(cudart HEADERS cuda_runtime_api.h cuda_profiler_api.h)
# The driver is often newer than the toolkit, and programs built with a newer one
# (PyTorch, TensorFlow) use what it adds.
set(GVIRTUS_DRIVER_INCLUDE "" CACHE PATH "Directory of a cuda.h newer than the one of the toolkit, for the driver interface")
gvirtus_wrap(cuda HEADERS cuda.h DEFINES __CUDA_API_VERSION_INTERNAL FILES libcuda.so.1 libcuda.so
        FIRST ${GVIRTUS_DRIVER_INCLUDE})
# The header has no macro that tells whether it declares these structures.
unset(_nvml_header CACHE)
find_file(_nvml_header nvml.h HINTS ${GVIRTUS_DRIVER_INCLUDE} ${GVIRTUS_CUDA_INCLUDE} NO_DEFAULT_PATH)
set(_nvml_defines)
if(_nvml_header)
    file(STRINGS ${_nvml_header} _prm REGEX "nvmlPRMCounterList_v1_t" LIMIT_COUNT 1)
    if(_prm)
        set(_nvml_defines GVIRTUS_NVML_PRM)
    endif()
endif()
gvirtus_wrap(nvml OUTPUT nvidia-ml HEADERS nvml.h DEFINES NVML_NO_UNVERSIONED_FUNC_DEFS ${_nvml_defines}
        FILES libnvidia-ml.so.1 libnvidia-ml.so FIRST ${GVIRTUS_DRIVER_INCLUDE})
gvirtus_wrap(cublas HEADERS cublas_api.h cublas.h gvirtus_cublasXt.h DEFINES CUBLASAPI=)
gvirtus_wrap(cublasLt HEADERS cublasLt.h)
gvirtus_wrap(cufft HEADERS cufft.h cufftXt.h gvirtus_cufft.h)
gvirtus_wrap(curand HEADERS curand.h)
gvirtus_wrap(cusolver HEADERS cusolverDn.h cusolverSp.h cusolverRf.h cusolverSp_LOWLEVEL_PREVIEW.h)
gvirtus_wrap(cusolverMg HEADERS cusolverMg.h)
gvirtus_wrap(cusparse HEADERS cusparse.h DEFINES CUSPARSE_ENABLE_EXPERIMENTAL_API)
gvirtus_wrap(nvjpeg HEADERS nvjpeg.h)
gvirtus_wrap(cudnn HEADERS cudnn.h INCLUDES ${GVIRTUS_CUDNN_ROOT}/include /usr/include /usr/include/x86_64-linux-gnu
        FILES libcudnn.so libcudnn.so.9 libcudnn.so.8)
foreach(_npp nppc nppial nppicc nppidei nppif nppig nppim nppist nppisu nppitc npps)
    gvirtus_wrap(${_npp} RULES npp HEADERS npp.h)
endforeach()
# cuFFTW and NVBLAS contain a copy of the runtime, which finds no GPU on a client. They have always had the version
# of cuFFT and of cuBLAS.
if(TARGET gvirtus-client-cufft AND TARGET gvirtus-client-cudart AND EXISTS ${GVIRTUS_HEADER_cufft}/cufftw.h)
    file(READ ${_out}/cufft.soname _soname)
    string(REPLACE "libcufft." "libcufftw." _soname "${_soname}")
    gvirtus_client(cufftw ${_soname} "fftw_*; fftwf_*;" ${_over}/cufftw.cpp ${GVIRTUS_HEADER_cufft}
            gvirtus-client-cufft gvirtus-client-cudart)
endif()
if(TARGET gvirtus-client-cublas AND TARGET gvirtus-client-cudart AND EXISTS ${GVIRTUS_HEADER_cublas}/nvblas.h)
    file(READ ${_out}/cublas.soname _soname)
    string(REPLACE "libcublas." "libnvblas." _soname "${_soname}")
    gvirtus_client(nvblas ${_soname} "[sdcz]????; [sdcz]????_; [sdcz]?????; [sdcz]?????_;" ${_over}/nvblas.cpp
            ${GVIRTUS_HEADER_cublas} gvirtus-client-cublas gvirtus-client-cudart)
endif()
# CUPTI measures the GPU from inside the driver, and calls itself without end if it finds functions private to the
# driver missing. This one answers that virtual devices are not supported, which programs expect.
set(_source)
if(GVIRTUS_FRONTEND_ONLY)
    if(EXISTS ${GVIRTUS_CUDA_EXPORTS}/cupti.exports)
        set(_source --exports ${GVIRTUS_CUDA_EXPORTS}/cupti.exports)
    endif()
else()
    find_library(GVIRTUS_LIBRARY_cupti cupti HINTS ${GVIRTUS_CUDA_ROOT}/extras/CUPTI/lib64 ${_library_hints})
    if(GVIRTUS_LIBRARY_cupti)
        get_filename_component(_real ${GVIRTUS_LIBRARY_cupti} REALPATH)
        set(_source --library-file ${_real})
    endif()
endif()
if(_source)
    execute_process(COMMAND ${GVIRTUS_PYTHON} ${_tool}/generate.py --library cupti --refuse --output ${_out} ${_source}
            RESULT_VARIABLE _result ERROR_VARIABLE _error)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "CUPTI: ${_error}")
    endif()
    file(READ ${_out}/cupti.soname _soname)
    gvirtus_client(cupti ${_soname} "cupti*;" ${_out}/cupti_frontend.cpp ${_over})
    install(FILES ${_out}/cupti.exports DESTINATION ${GVIRTUS_HOME}/share/gvirtus)
endif()
# Compilers do not need a GPU, but clients without a toolkit (such as ARM boards
# and macOS) can use the ones of the backend.
option(GVIRTUS_REMOTE_COMPILERS "Also forward NVRTC and nvJitLink" OFF)
if(GVIRTUS_REMOTE_COMPILERS)
    gvirtus_wrap(nvrtc HEADERS nvrtc.h)
    gvirtus_wrap(nvJitLink HEADERS nvJitLink.h)
endif()
