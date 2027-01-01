cmake_minimum_required(VERSION 3.17)
project(GVirtuS VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GVIRTUS_ENABLE_RDMA "Build the legacy RDMA communicator" OFF)
option(GVIRTUS_BUILD_TESTS "Build GVirtuS unit tests" OFF)
option(GVIRTUS_BUILD_CUDA_PLUGINS "Build CUDA API frontend/backend plugins" ON)
set(GVIRTUS_PLUGIN_SET "generated" CACHE STRING "generated: wrappers derived from the installed CUDA headers; legacy: hand-written ones")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    option(GVIRTUS_FRONTEND_ONLY "Build only the client side of the CUDA plugins" OFF)
else()
    option(GVIRTUS_FRONTEND_ONLY "Build only the client side of the CUDA plugins" ON)
endif()
option(GVIRTUS_BUILD_EXAMPLES "Build GVirtuS examples" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS ON)

if("$ENV{GVIRTUS_HOME}" STREQUAL "")
    message(STATUS "Setting GVIRTUS_HOME=$ENV{HOME}/GVirtuS")
    set(GVIRTUS_HOME "$ENV{HOME}/GVirtuS")
    set(ENV{GVIRTUS_HOME} "${GVIRTUS_HOME}")
else()
    message(STATUS "Using GVIRTUS_HOME=$ENV{GVIRTUS_HOME}")
    set(GVIRTUS_HOME "$ENV{GVIRTUS_HOME}")
endif()

include(cmake/GVirtuS.cmake)

add_library(gvirtus-common SHARED
        src/common/ClientFunctions.cpp
        src/common/DeviceStage.cpp
        src/common/Decoder.cpp
        src/common/Encoder.cpp
        src/common/JSON.cpp
        src/common/LD_Lib.cpp
        src/common/MessageDispatcher.cpp
        src/common/Mutex.cpp
        src/common/Observable.cpp
        src/common/Observer.cpp
        src/common/SignalException.cpp
        src/common/SignalState.cpp
        src/common/Util.cpp)

add_dependencies(gvirtus-common log4cplus)

target_link_libraries(gvirtus-common ${GVIRTUS_FILESYSTEM_LIBRARY} Threads::Threads ${CMAKE_DL_LIBS} ${LIBLOG4CPLUS})

gvirtus_install_target(gvirtus-common)

add_library(gvirtus-protocol-v2 STATIC
        src/protocol/v2/AsyncEngine.cpp
        src/protocol/v2/CudaAbi.cpp
        src/protocol/v2/CudartMemory.cpp
        src/protocol/v2/Connection.cpp
        src/protocol/v2/Frame.cpp
        src/protocol/v2/KernelMetadata.cpp
        src/protocol/v2/ManagedMemory.cpp
        src/protocol/v2/Message.cpp
        src/protocol/v2/MessageStream.cpp
        src/protocol/v2/Negotiation.cpp
        src/protocol/v2/VirtualMemory.cpp
        src/protocol/v2/VirtualObjects.cpp)
target_include_directories(gvirtus-protocol-v2 PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_compile_features(gvirtus-protocol-v2 PUBLIC cxx_std_17)
gvirtus_install_target(gvirtus-protocol-v2)

add_library(gvirtus-transport-v2 STATIC
        src/transport/v2/Selection.cpp
        src/transport/v2/Transport.cpp)
if(NOT WIN32)
    target_sources(gvirtus-transport-v2 PRIVATE
            src/transport/v2/TcpTransport.cpp
            src/transport/v2/UnixSocketTransport.cpp)
endif()
target_include_directories(gvirtus-transport-v2 PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_compile_features(gvirtus-transport-v2 PUBLIC cxx_std_17)
gvirtus_install_target(gvirtus-transport-v2)
if(GVIRTUS_BUNDLED_JSON)
    install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/nlohmann DESTINATION ${GVIRTUS_HOME}/include)
endif()
if(GVIRTUS_BUNDLED_LOG4CPLUS)
    install(DIRECTORY ${EXTERNAL_INSTALL_LOCATION}/include/log4cplus DESTINATION ${GVIRTUS_HOME}/include)
    install(DIRECTORY ${EXTERNAL_INSTALL_LOCATION}/lib DESTINATION ${GVIRTUS_HOME})
endif()
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/etc DESTINATION ${GVIRTUS_HOME})
install(PROGRAMS tools/gvirtus-run DESTINATION ${GVIRTUS_HOME}/bin)

add_library(gvirtus-communicators SHARED
        src/communicators/Buffer.cpp
        src/communicators/CommunicatorFactory.cpp
        src/communicators/Endpoint_Tcp.cpp
        src/communicators/Endpoint_Rdma.cpp
        src/communicators/EndpointFactory.cpp
        src/communicators/Result.cpp
        src/communicators/Security.cpp
        src/communicators/Streaming.cpp
        )
target_link_libraries(gvirtus-communicators gvirtus-common ${CMAKE_DL_LIBS})
gvirtus_install_target(gvirtus-communicators)

## TCP COMMUNICATOR
add_library(gvirtus-communicators-tcp SHARED
        src/communicators/tcp/TcpCommunicator.cpp)
target_link_libraries(gvirtus-communicators-tcp gvirtus-communicators)
gvirtus_install_target(gvirtus-communicators-tcp)

## OPTIONAL PROTECTION OF THE CONNECTIONS
set(GVIRTUS_SECURITY "AUTO" CACHE STRING "Authentication and encryption of the connections: AUTO (if OpenSSL is found), ON, OFF")
if(NOT GVIRTUS_SECURITY STREQUAL "OFF")
    if(GVIRTUS_SECURITY STREQUAL "AUTO")
        find_package(OpenSSL 1.1.1)
    else()
        find_package(OpenSSL 1.1.1 REQUIRED)
    endif()
    if(OPENSSL_FOUND)
        add_library(gvirtus-communicators-secure SHARED src/communicators/secure/SecureCommunicator.cpp)
        target_link_libraries(gvirtus-communicators-secure PRIVATE gvirtus-communicators OpenSSL::SSL OpenSSL::Crypto)
        gvirtus_install_target(gvirtus-communicators-secure)
    else()
        message(STATUS "OpenSSL not found: connections cannot be authenticated or encrypted")
    endif()
endif()

if(GVIRTUS_ENABLE_RDMA)
    find_path(GVIRTUS_RDMA_INCLUDE_DIR rdma/rdma_cma.h REQUIRED)
    find_library(GVIRTUS_RDMACM_LIBRARY rdmacm REQUIRED)
    find_library(GVIRTUS_IBVERBS_LIBRARY ibverbs REQUIRED)

    add_library(gvirtus-communicators-ib SHARED
            src/communicators/rdma/RdmaCommunicator.cpp)
    target_include_directories(gvirtus-communicators-ib PRIVATE ${GVIRTUS_RDMA_INCLUDE_DIR})
    target_link_libraries(gvirtus-communicators-ib PRIVATE
            gvirtus-communicators
            ${GVIRTUS_RDMACM_LIBRARY}
            ${GVIRTUS_IBVERBS_LIBRARY})
    gvirtus_install_target(gvirtus-communicators-ib)
endif()

add_library(gvirtus-frontend SHARED
        src/frontend/AddressSpace.cpp
        src/frontend/Call.cpp
        src/frontend/Frontend.cpp
        src/frontend/GraphMemory.cpp
        src/frontend/HostFunctions.cpp
        src/frontend/HostMemory.cpp
        src/frontend/SparseObjects.cpp)
target_link_libraries(gvirtus-frontend gvirtus-communicators Threads::Threads)
gvirtus_install_target(gvirtus-frontend)

# The server relies on Linux process and socket facilities. Other systems, such
# as macOS, can only be clients.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(gvirtus-backend
            src/backend/Backend.cpp
            src/backend/main.cpp
            src/backend/Process.cpp
            src/backend/Property.cpp
            src/backend/Session.cpp)
    target_link_libraries(gvirtus-backend gvirtus-communicators Threads::Threads)
    gvirtus_install_target(gvirtus-backend)
endif()

if(GVIRTUS_BUILD_CUDA_PLUGINS)
    if(GVIRTUS_PLUGIN_SET STREQUAL "legacy")
        add_subdirectory(plugins/cublas)
        add_subdirectory(plugins/cudart)
        add_subdirectory(plugins/cufft)
        add_subdirectory(plugins/curand)
        add_subdirectory(plugins/cudnn)
    else()
        add_subdirectory(plugins/generated)
    endif()
endif()

#add_subdirectory(tools/protocol-generator)

if(GVIRTUS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(GVIRTUS_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
