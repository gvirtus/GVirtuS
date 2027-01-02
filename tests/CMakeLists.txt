if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Tests use assert for both checks and fixture setup. Keep those checks
    # active in Release configurations as well.
    add_compile_options(-UNDEBUG)
endif()

if(NOT WIN32)
    add_executable(tcp-communicator-test
            transport/TcpCommunicatorTest.cpp
            ${PROJECT_SOURCE_DIR}/src/communicators/tcp/TcpCommunicator.cpp)
    target_include_directories(tcp-communicator-test PRIVATE
            ${PROJECT_SOURCE_DIR}/src/communicators/tcp)
    target_compile_definitions(tcp-communicator-test PRIVATE
            GVIRTUS_TCP_NO_PLUGIN_FACTORY)
    add_test(NAME tcp-communicator-lifecycle COMMAND tcp-communicator-test)

    if(TARGET gvirtus-communicators-secure)
        add_executable(secure-communicator-test
                transport/SecureCommunicatorTest.cpp
                ${PROJECT_SOURCE_DIR}/src/communicators/secure/SecureCommunicator.cpp
                ${PROJECT_SOURCE_DIR}/src/communicators/tcp/TcpCommunicator.cpp)
        target_include_directories(secure-communicator-test PRIVATE
                ${PROJECT_SOURCE_DIR}/src/communicators/tcp)
        # So few records for each key that the test renews it hundreds of times.
        target_compile_definitions(secure-communicator-test PRIVATE GVIRTUS_TCP_NO_PLUGIN_FACTORY GVIRTUS_TLS_KEY_RECORDS=50)
        target_link_libraries(secure-communicator-test PRIVATE OpenSSL::SSL OpenSSL::Crypto Threads::Threads)
        add_test(NAME secure-communicator COMMAND secure-communicator-test)
    endif()
endif()

add_executable(backend-arguments-test backend/ArgumentsTest.cpp)
target_link_libraries(backend-arguments-test PRIVATE gvirtus-communicators)
add_test(NAME backend-arguments COMMAND backend-arguments-test)

add_executable(pack-test transport/PackTest.cpp)
target_link_libraries(pack-test PRIVATE gvirtus-communicators)
add_test(NAME pack COMMAND pack-test)

if(NOT WIN32)
    add_executable(host-places-test backend/HostPlacesTest.cpp)
    target_link_libraries(host-places-test PRIVATE gvirtus-common Threads::Threads)
    add_test(NAME host-places COMMAND host-places-test)

    add_executable(shared-memory-test frontend/SharedMemoryTest.cpp)
    target_link_libraries(shared-memory-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME shared-memory COMMAND shared-memory-test)

    add_executable(caches-test frontend/CachesTest.cpp)
    target_link_libraries(caches-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME caches COMMAND caches-test)

    add_executable(lanes-test frontend/LanesTest.cpp ${PROJECT_SOURCE_DIR}/src/communicators/tcp/TcpCommunicator.cpp)
    target_compile_definitions(lanes-test PRIVATE GVIRTUS_TCP_NO_PLUGIN_FACTORY)
    target_link_libraries(lanes-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME lanes COMMAND lanes-test)

    add_executable(threads-test frontend/ThreadsTest.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")  # the functions of the C library that it replaces
        target_sources(threads-test PRIVATE ${PROJECT_SOURCE_DIR}/src/frontend/SystemCalls.cpp)
    endif()
    target_link_libraries(threads-test PRIVATE gvirtus-frontend Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME threads COMMAND threads-test)
endif()

if(TARGET gvirtus-backend)
    add_executable(session-test backend/SessionTest.cpp
            ${PROJECT_SOURCE_DIR}/src/backend/Session.cpp
            ${PROJECT_SOURCE_DIR}/src/communicators/tcp/TcpCommunicator.cpp)
    target_include_directories(session-test PRIVATE
            ${PROJECT_SOURCE_DIR}/src/backend ${PROJECT_SOURCE_DIR}/src/communicators/tcp)
    target_compile_definitions(session-test PRIVATE GVIRTUS_TCP_NO_PLUGIN_FACTORY)
    target_link_libraries(session-test PRIVATE gvirtus-communicators ${LIBLOG4CPLUS} Threads::Threads)
    add_test(NAME session COMMAND session-test)

    add_executable(devices-test backend/DevicesTest.cpp ${PROJECT_SOURCE_DIR}/src/backend/Devices.cpp)
    target_link_libraries(devices-test PRIVATE gvirtus-communicators)
    add_test(NAME devices COMMAND devices-test)
endif()

add_executable(client-functions-test backend/ClientFunctionsTest.cpp)
target_include_directories(client-functions-test PRIVATE ${PROJECT_SOURCE_DIR}/plugins/generated/overrides)
target_link_libraries(client-functions-test PRIVATE gvirtus-common Threads::Threads)
add_test(NAME client-functions COMMAND client-functions-test)

add_custom_target(gvirtus-hardware-independent-tests DEPENDS
        backend-arguments-test
        client-functions-test
        pack-test
        tcp-communicator-test)
if(TARGET shared-memory-test)
    add_dependencies(gvirtus-hardware-independent-tests shared-memory-test caches-test host-places-test lanes-test threads-test)
endif()
if(TARGET session-test)
    add_dependencies(gvirtus-hardware-independent-tests session-test devices-test)
endif()
if(TARGET secure-communicator-test)
    add_dependencies(gvirtus-hardware-independent-tests secure-communicator-test)
endif()

# The client is loaded in programs made by any compiler. It must not share with them what differs between versions
# of GCC.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_NM)
    add_test(NAME client-symbols
            COMMAND sh -c "! ${CMAKE_NM} -DC $<TARGET_FILE:gvirtus-frontend> | grep std::filesystem")
    # Nor have a library that starts threads in the program.
    add_test(NAME client-libraries
            COMMAND sh -c "! ldd $<TARGET_FILE:gvirtus-frontend> | grep log4cplus")
endif()
