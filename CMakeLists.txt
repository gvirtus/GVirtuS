cmake_minimum_required(VERSION 3.17)
project(GVirtuS VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GVIRTUS_ENABLE_RDMA "Build the InfiniBand communicator" OFF)
option(GVIRTUS_BUILD_TESTS "Build GVirtuS unit tests" OFF)
option(GVIRTUS_BUILD_CUDA_PLUGINS "Build CUDA API frontend/backend plugins" ON)
set(GVIRTUS_PLUGIN_SET "generated" CACHE STRING "generated: wrappers derived from the installed CUDA headers; legacy: hand-written ones")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    option(GVIRTUS_FRONTEND_ONLY "Build only the client side of the CUDA plugins" OFF)
else()
    option(GVIRTUS_FRONTEND_ONLY "Build only the client side of the CUDA plugins" ON)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS ON)

# The installation directory is kept in the cache. The build configures again by itself when the generator or
# its rules change, and the environment of that build may lack GVIRTUS_HOME: it must not install elsewhere.
if(NOT "$ENV{GVIRTUS_HOME}" STREQUAL "")
    set(GVIRTUS_HOME "$ENV{GVIRTUS_HOME}" CACHE PATH "Installation directory" FORCE)
elseif(NOT GVIRTUS_HOME)
    set(GVIRTUS_HOME "$ENV{HOME}/GVirtuS" CACHE PATH "Installation directory")
endif()
set(ENV{GVIRTUS_HOME} "${GVIRTUS_HOME}")
message(STATUS "Using GVIRTUS_HOME=${GVIRTUS_HOME}")

include(cmake/GVirtuS.cmake)

add_library(gvirtus-common SHARED
        src/common/ClientFunctions.cpp
        src/common/DeviceStage.cpp
        src/common/Decoder.cpp
        src/common/Encoder.cpp
        src/common/HostPlaces.cpp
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

# Not log4cplus, which only the server uses: in the client its threads would be threads of the program, and a process
# that the program makes with fork(), and ends with exit(), would wait for them for ever.
target_link_libraries(gvirtus-common Threads::Threads ${CMAKE_DL_LIBS})

gvirtus_install_target(gvirtus-common)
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
        src/communicators/Pack.cpp
        src/communicators/Transfer.cpp
        )
target_link_libraries(gvirtus-communicators gvirtus-common Threads::Threads ${CMAKE_DL_LIBS})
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
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # Headers of another OpenSSL, such as one in /usr/local/include, must stop the build, not the server.
            target_link_options(gvirtus-communicators-secure PRIVATE -Wl,--no-undefined)
        endif()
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

option(GVIRTUS_ENABLE_UCX "Build the UCX communicator" OFF)
if(GVIRTUS_ENABLE_UCX)
    # Set CMAKE_PREFIX_PATH, or UCX_ROOT, if it is not in a system folder.
    find_path(GVIRTUS_UCX_INCLUDE_DIR ucp/api/ucp.h HINTS ${UCX_ROOT}/include REQUIRED)
    find_library(GVIRTUS_UCP_LIBRARY ucp HINTS ${UCX_ROOT}/lib REQUIRED)
    find_library(GVIRTUS_UCS_LIBRARY ucs HINTS ${UCX_ROOT}/lib REQUIRED)
    add_library(gvirtus-communicators-ucx SHARED src/communicators/ucx/UcxCommunicator.cpp)
    target_include_directories(gvirtus-communicators-ucx SYSTEM PRIVATE ${GVIRTUS_UCX_INCLUDE_DIR})
    target_link_libraries(gvirtus-communicators-ucx PRIVATE gvirtus-communicators ${GVIRTUS_UCP_LIBRARY} ${GVIRTUS_UCS_LIBRARY})
    get_filename_component(GVIRTUS_UCX_LIBRARY_DIR ${GVIRTUS_UCP_LIBRARY} DIRECTORY)
    set_property(TARGET gvirtus-communicators-ucx APPEND PROPERTY INSTALL_RPATH ${GVIRTUS_UCX_LIBRARY_DIR})
    gvirtus_install_target(gvirtus-communicators-ucx)
endif()

add_library(gvirtus-frontend SHARED
        src/frontend/AddressSpace.cpp
        src/frontend/Caches.cpp
        src/frontend/Call.cpp
        src/frontend/Frontend.cpp
        src/frontend/GraphMemory.cpp
        src/frontend/HostFunctions.cpp
        src/frontend/HostMemory.cpp
        src/frontend/Lanes.cpp
        src/frontend/Servers.cpp
        src/frontend/SparseObjects.cpp
        src/frontend/Threads.cpp)
target_link_libraries(gvirtus-frontend gvirtus-communicators Threads::Threads)
gvirtus_install_target(gvirtus-frontend)

# The server relies on Linux process and socket facilities. Other systems, such
# as macOS, can only be clients.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(gvirtus-backend
            src/backend/Backend.cpp
            src/backend/Devices.cpp
            src/backend/main.cpp
            src/backend/Process.cpp
            src/backend/Property.cpp
            src/backend/Session.cpp)
    target_link_libraries(gvirtus-backend gvirtus-communicators ${LIBLOG4CPLUS} ${GVIRTUS_FILESYSTEM_LIBRARY} Threads::Threads)
    # The low addresses are of the clients, whose programs often are at a fixed place: see common/HostPlaces.h.
    include(CheckPIESupported)
    check_pie_supported(LANGUAGES CXX)
    set_target_properties(gvirtus-backend PROPERTIES POSITION_INDEPENDENT_CODE ON)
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
