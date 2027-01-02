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
        target_compile_definitions(secure-communicator-test PRIVATE GVIRTUS_TCP_NO_PLUGIN_FACTORY)
        target_link_libraries(secure-communicator-test PRIVATE OpenSSL::SSL OpenSSL::Crypto Threads::Threads)
        add_test(NAME secure-communicator COMMAND secure-communicator-test)
    endif()
endif()

add_executable(backend-arguments-test backend/ArgumentsTest.cpp)
target_link_libraries(backend-arguments-test PRIVATE gvirtus-communicators)
add_test(NAME backend-arguments COMMAND backend-arguments-test)

if(NOT WIN32)
    add_executable(shared-memory-test frontend/SharedMemoryTest.cpp)
    target_link_libraries(shared-memory-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME shared-memory COMMAND shared-memory-test)

    add_executable(lanes-test frontend/LanesTest.cpp ${PROJECT_SOURCE_DIR}/src/communicators/tcp/TcpCommunicator.cpp)
    target_compile_definitions(lanes-test PRIVATE GVIRTUS_TCP_NO_PLUGIN_FACTORY)
    target_link_libraries(lanes-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME lanes COMMAND lanes-test)
endif()

add_executable(client-functions-test backend/ClientFunctionsTest.cpp)
target_include_directories(client-functions-test PRIVATE ${PROJECT_SOURCE_DIR}/plugins/generated/overrides)
target_link_libraries(client-functions-test PRIVATE gvirtus-common Threads::Threads)
add_test(NAME client-functions COMMAND client-functions-test)

add_custom_target(gvirtus-hardware-independent-tests DEPENDS
        backend-arguments-test
        client-functions-test
        tcp-communicator-test)
if(TARGET shared-memory-test)
    add_dependencies(gvirtus-hardware-independent-tests shared-memory-test lanes-test)
endif()
if(TARGET secure-communicator-test)
    add_dependencies(gvirtus-hardware-independent-tests secure-communicator-test)
endif()
