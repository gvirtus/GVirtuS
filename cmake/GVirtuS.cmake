include_directories(include)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DGVIRTUS_HOME=\\\"${GVIRTUS_HOME}\\\"")
# Installed libraries find each other without LD_LIBRARY_PATH.
set(CMAKE_BUILD_WITH_INSTALL_RPATH OFF)
if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path;@loader_path/..;@loader_path/../lib")
else()
    set(CMAKE_INSTALL_RPATH "$ORIGIN:$ORIGIN/..:$ORIGIN/../lib")
endif()

# log4cplus: use the system package when available, otherwise build a private copy.
include(ExternalProject)
set(EXTERNAL_INSTALL_LOCATION ${CMAKE_CURRENT_BINARY_DIR}/external)
option(GVIRTUS_USE_SYSTEM_LOG4CPLUS "Prefer an installed log4cplus" ON)
if(GVIRTUS_USE_SYSTEM_LOG4CPLUS)
    find_path(LOG4CPLUS_INCLUDE_DIR log4cplus/initializer.h)
    find_library(LOG4CPLUS_LIBRARY log4cplus)
endif()
if(LOG4CPLUS_INCLUDE_DIR AND LOG4CPLUS_LIBRARY)
    message(STATUS "Using system log4cplus: ${LOG4CPLUS_LIBRARY}")
    set(LIBLOG4CPLUS ${LOG4CPLUS_LIBRARY})
    include_directories(${LOG4CPLUS_INCLUDE_DIR})
    add_custom_target(log4cplus)
    set(GVIRTUS_BUNDLED_LOG4CPLUS OFF)
else()
    set(GVIRTUS_BUNDLED_LOG4CPLUS ON)
    set(LIBLOG4CPLUS ${EXTERNAL_INSTALL_LOCATION}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}log4cplus${CMAKE_SHARED_LIBRARY_SUFFIX})
    ExternalProject_Add(log4cplus
            URL https://github.com/log4cplus/log4cplus/releases/download/REL_2_0_8/log4cplus-2.0.8.tar.gz
                https://downloads.sourceforge.net/project/log4cplus/log4cplus-stable/2.0.8/log4cplus-2.0.8.tar.gz
            URL_HASH SHA256=cdc3c738e00be84d8d03b580816b9f12628ecc1d71e1395080c802615d2d9ced
            TIMEOUT 360
            CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${EXTERNAL_INSTALL_LOCATION}
                       -DCMAKE_INSTALL_LIBDIR=lib
                       -DCMAKE_BUILD_TYPE=Release
                       -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                       -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                       -DCMAKE_POLICY_VERSION_MINIMUM=3.5
                       -DLOG4CPLUS_BUILD_TESTING=OFF
                       -DLOG4CPLUS_BUILD_LOGGINGSERVER=OFF
                       -DLOG4CPLUS_ENABLE_DECORATED_LIBRARY_NAME=OFF
                       -DUNICODE=OFF
                       -DWITH_UNIT_TESTS=OFF
            BUILD_BYPRODUCTS ${LIBLOG4CPLUS})
    file(MAKE_DIRECTORY ${EXTERNAL_INSTALL_LOCATION}/include)
    include_directories(${EXTERNAL_INSTALL_LOCATION}/include)
endif()

# nlohmann/json: header only, fetched once at configure time and verified.
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp)
if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    set(GVIRTUS_BUNDLED_JSON ON)
    file(DOWNLOAD https://github.com/nlohmann/json/releases/download/v3.7.3/json.hpp
            ${CMAKE_CURRENT_BINARY_DIR}/include/nlohmann/json.hpp
            EXPECTED_HASH SHA256=3b5d2b8f8282b80557091514d8ab97e27f9574336c804ee666fda673a9b59926)
    include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)
else()
    include_directories(${NLOHMANN_JSON_INCLUDE_DIR})
endif()

# std::filesystem lives in a separate archive before GCC 9.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
    set(GVIRTUS_FILESYSTEM_LIBRARY stdc++fs)
endif()

find_package(Threads REQUIRED)

if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/gvirtus)
    message(STATUS "Installing ${CMAKE_CURRENT_SOURCE_DIR}/include/gvirtus to ${GVIRTUS_HOME}/include")
    install(DIRECTORY include/gvirtus DESTINATION ${GVIRTUS_HOME}/include)
endif()

macro(gvirtus_install_target target_name)
    install(TARGETS ${target_name}
            LIBRARY DESTINATION ${GVIRTUS_HOME}/lib
            ARCHIVE DESTINATION ${GVIRTUS_HOME}/lib
            RUNTIME DESTINATION ${GVIRTUS_HOME}/bin
            INCLUDES DESTINATION ${GVIRTUS_HOME}/include)
endmacro()

function(gvirtus_add_backend)
    if(ARGC LESS 3)
        message(FATAL_ERROR "Usage: gvirtus_add_backend(wrapped_library version source1 ...)")
    endif()
    list(GET ARGV 0 wrapped_library)
    list(REMOVE_AT ARGV 0)
    list(GET ARGV 0 version)
    list(REMOVE_AT ARGV 0)
    if(NOT "${PROJECT_NAME}" STREQUAL "gvirtus-plugin-${wrapped_library}")
        message(FATAL_ERROR "This project should be named gvirtus-plugin-${wrapped_library}")
    endif()
    add_library(${PROJECT_NAME} SHARED
            ${ARGV})
    target_link_libraries(${PROJECT_NAME} ${LIBLOG4CPLUS} gvirtus-common gvirtus-communicators)
    install(TARGETS ${PROJECT_NAME}
            LIBRARY DESTINATION ${GVIRTUS_HOME}/lib)
endfunction()

function(gvirtus_add_frontend)
    if(ARGC LESS 3)
        message(FATAL_ERROR "Usage: gvirtus_add_frontend(wrapped_library version source1 ...)")
    endif()
    list(GET ARGV 0 wrapped_library)
    list(REMOVE_AT ARGV 0)
    list(GET ARGV 0 version)
    list(REMOVE_AT ARGV 0)
    add_library(${wrapped_library} SHARED
            ${ARGV})
    target_link_libraries(${wrapped_library} ${LIBLOG4CPLUS} gvirtus-common gvirtus-communicators gvirtus-frontend)
    set_target_properties(${wrapped_library} PROPERTIES VERSION ${version})
    string(REGEX REPLACE "\\..*" "" soversion ${version})
    set_target_properties(${wrapped_library} PROPERTIES SOVERSION ${soversion})
    string(TOUPPER "LIB${wrapped_library}_${version}" script)
    set(script "${script} {\n local:\n*;\n};")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/lib${wrapped_library}.map "${script}")
    install(TARGETS ${wrapped_library}
            LIBRARY DESTINATION ${GVIRTUS_HOME}/lib/frontend)
endfunction()
