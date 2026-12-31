/**
 * @mainpage gVirtuS - A GPGPU transparent virtualization component
 *
 * @section Introduction
 * gVirtuS tries to fill the gap between in-house hosted computing clusters,
 * equipped with GPGPUs devices, and pay-for-use high performance virtual
 * clusters deployed  via public or private computing clouds. gVirtuS allows an
 * instanced virtual machine to access GPGPUs in a transparent way, with an
 * overhead  slightly greater than a real machine/GPGPU setup. gVirtuS is
 * hypervisor independent, and, even though it currently virtualizes nVIDIA CUDA
 * based GPUs, it is not limited to a specific brand technology. The performance
 * of the components of gVirtuS is assessed through a suite of tests in
 * different deployment scenarios, such as providing GPGPU power to cloud
 * computing based HPC clusters and sharing remotely hosted GPGPUs among HPC
 * nodes.
 */

#include <cstdlib> /* getenv */
#include <unistd.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <string>

#include "gvirtus/backend/Backend.h"
#include "gvirtus/backend/Property.h"

#include "log4cplus/configurator.h"
#include "log4cplus/consoleappender.h"
#include "log4cplus/initializer.h"
#include "log4cplus/layout.h"
#include "log4cplus/logger.h"
#include "log4cplus/loggingmacros.h"

log4cplus::Logger logger;

std::string getEnvVar(std::string const & key) {
    char * env_var = getenv(key.c_str());
    return (env_var == nullptr) ? std::string("") : std::string(env_var);
}

void loggerConfig() {
    // Logger configuration
    static log4cplus::Initializer initializer;
    log4cplus::SharedAppenderPtr appender(new log4cplus::ConsoleAppender(true, true));
    appender->setLayout(std::unique_ptr<log4cplus::Layout>(
        new log4cplus::PatternLayout(LOG4CPLUS_TEXT("%D{%Y-%m-%d %H:%M:%S.%q} %-5p %c - %m%n"))));
    log4cplus::Logger::getRoot().addAppender(appender);
    logger = log4cplus::Logger::getInstance(LOG4CPLUS_TEXT("GVirtuS"));

    // Set the logging level
    std::string logLevelString = getEnvVar("GVIRTUS_LOGLEVEL");
    log4cplus::LogLevel logLevel = logLevelString.empty() ? log4cplus::INFO_LOG_LEVEL : std::stoi(logLevelString);

    logger.setLogLevel(logLevel);
}

int main(int argc, char **argv) {
    loggerConfig();

    LOG4CPLUS_INFO(logger, "🛈  - GVirtuS backend: 0.0.12 version");

    std::string config_path;
    if (argc > 1) {
        config_path = argv[1];
    } else if (!(config_path = getEnvVar("GVIRTUS_CONFIG")).empty()) {
        // explicit configuration
    } else if (!getEnvVar("GVIRTUS_HOME").empty()) {
        config_path = getEnvVar("GVIRTUS_HOME") + "/etc/properties.json";
    } else {
        config_path = "./properties.json";
    }

    LOG4CPLUS_INFO(logger, "🛈  - Configuration: " << config_path);

    bool ok = false;
    try {
        gvirtus::backend::Backend backend(config_path);

        LOG4CPLUS_INFO(logger, "🛈  - [Process " << getpid() << "] Up and running!");
        ok = backend.Start();
    }
    catch (std::string & exc) {
        LOG4CPLUS_ERROR(logger, "✖ - Exception:" << exc);
    }
    catch (const char * exc) {
        LOG4CPLUS_ERROR(logger, "✖ - Exception:" << exc);
    }

    catch (const std::exception & exc) {
        LOG4CPLUS_ERROR(logger, "✖ - Exception: " << exc.what());
    }

    LOG4CPLUS_INFO(logger, "🛈  - [Process " << getpid() << "] Shutdown");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
