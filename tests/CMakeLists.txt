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

    add_executable(tcp-transport-v2-test transport/TcpTransportV2Test.cpp)
    target_link_libraries(tcp-transport-v2-test PRIVATE gvirtus-transport-v2)
    add_test(NAME tcp-transport-v2 COMMAND tcp-transport-v2-test)

    add_executable(unix-socket-transport-v2-test
            transport/UnixSocketTransportTest.cpp)
    target_link_libraries(unix-socket-transport-v2-test PRIVATE
            gvirtus-transport-v2)
    add_test(NAME unix-socket-transport-v2
            COMMAND unix-socket-transport-v2-test)
endif()

add_executable(backend-arguments-test backend/ArgumentsTest.cpp)
target_link_libraries(backend-arguments-test PRIVATE gvirtus-communicators)
add_test(NAME backend-arguments COMMAND backend-arguments-test)

if(NOT WIN32)
    add_executable(shared-memory-test frontend/SharedMemoryTest.cpp)
    target_link_libraries(shared-memory-test PRIVATE gvirtus-frontend Threads::Threads)
    add_test(NAME shared-memory COMMAND shared-memory-test)
endif()

add_executable(client-functions-test backend/ClientFunctionsTest.cpp)
target_include_directories(client-functions-test PRIVATE ${PROJECT_SOURCE_DIR}/plugins/generated/overrides)
target_link_libraries(client-functions-test PRIVATE gvirtus-common Threads::Threads)
add_test(NAME client-functions COMMAND client-functions-test)

add_executable(protocol-v2-frame-test protocol/FrameTest.cpp)
target_link_libraries(protocol-v2-frame-test PRIVATE gvirtus-protocol-v2)
add_test(NAME protocol-v2-frame COMMAND protocol-v2-frame-test)

add_executable(protocol-v2-message-test protocol/MessageTest.cpp)
target_link_libraries(protocol-v2-message-test PRIVATE gvirtus-protocol-v2)
add_test(NAME protocol-v2-message COMMAND protocol-v2-message-test)

add_executable(protocol-v2-message-stream-test protocol/MessageStreamTest.cpp)
target_link_libraries(protocol-v2-message-stream-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-message-stream
        COMMAND protocol-v2-message-stream-test)

add_executable(protocol-v2-negotiation-test protocol/NegotiationTest.cpp)
target_link_libraries(protocol-v2-negotiation-test PRIVATE gvirtus-protocol-v2)
add_test(NAME protocol-v2-negotiation COMMAND protocol-v2-negotiation-test)

add_executable(protocol-v2-connection-test protocol/ConnectionTest.cpp)
target_link_libraries(protocol-v2-connection-test PRIVATE gvirtus-protocol-v2)
add_test(NAME protocol-v2-connection COMMAND protocol-v2-connection-test)

add_executable(protocol-v2-virtual-memory-test
        virtualization/VirtualMemoryTest.cpp)
target_link_libraries(protocol-v2-virtual-memory-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-virtual-memory
        COMMAND protocol-v2-virtual-memory-test)

add_executable(protocol-v2-virtual-objects-test
        virtualization/VirtualObjectsTest.cpp)
target_link_libraries(protocol-v2-virtual-objects-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-virtual-objects
        COMMAND protocol-v2-virtual-objects-test)

add_executable(protocol-v2-cuda-abi-test protocol/CudaAbiTest.cpp)
target_link_libraries(protocol-v2-cuda-abi-test PRIVATE gvirtus-protocol-v2)
add_test(NAME protocol-v2-cuda-abi COMMAND protocol-v2-cuda-abi-test)

add_executable(protocol-v2-cudart-memory-test protocol/CudartMemoryTest.cpp)
target_link_libraries(protocol-v2-cudart-memory-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-cudart-memory COMMAND protocol-v2-cudart-memory-test)

add_executable(protocol-v2-managed-memory-test
        unified_memory/ManagedMemoryTest.cpp)
target_link_libraries(protocol-v2-managed-memory-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-managed-memory
        COMMAND protocol-v2-managed-memory-test)

add_executable(protocol-v2-kernel-metadata-test
        kernel_metadata/KernelMetadataTest.cpp)
target_link_libraries(protocol-v2-kernel-metadata-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-kernel-metadata
        COMMAND protocol-v2-kernel-metadata-test)

add_executable(protocol-v2-async-engine-test protocol/AsyncEngineTest.cpp)
target_link_libraries(protocol-v2-async-engine-test PRIVATE
        gvirtus-protocol-v2)
add_test(NAME protocol-v2-async-engine COMMAND protocol-v2-async-engine-test)

add_executable(transport-v2-contract-test transport/TransportContractTest.cpp)
target_link_libraries(transport-v2-contract-test PRIVATE
        gvirtus-transport-v2 Threads::Threads)
add_test(NAME transport-v2-contract COMMAND transport-v2-contract-test)

add_executable(transport-v2-selection-test transport/SelectionTest.cpp)
target_link_libraries(transport-v2-selection-test PRIVATE gvirtus-transport-v2)
add_test(NAME transport-v2-selection COMMAND transport-v2-selection-test)

add_custom_target(gvirtus-hardware-independent-tests DEPENDS
        backend-arguments-test
        client-functions-test
        tcp-communicator-test
        tcp-transport-v2-test
        unix-socket-transport-v2-test
        protocol-v2-frame-test
        protocol-v2-message-test
        protocol-v2-message-stream-test
        protocol-v2-negotiation-test
        protocol-v2-connection-test
        protocol-v2-virtual-memory-test
        protocol-v2-virtual-objects-test
        protocol-v2-cuda-abi-test
        protocol-v2-cudart-memory-test
        protocol-v2-managed-memory-test
        protocol-v2-kernel-metadata-test
        protocol-v2-async-engine-test
        transport-v2-contract-test)
add_dependencies(gvirtus-hardware-independent-tests
        transport-v2-selection-test)
if(TARGET shared-memory-test)
    add_dependencies(gvirtus-hardware-independent-tests shared-memory-test)
endif()
if(TARGET secure-communicator-test)
    add_dependencies(gvirtus-hardware-independent-tests secure-communicator-test)
endif()
