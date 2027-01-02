#include "gvirtus/backend/Backend.h"

#include <gvirtus/communicators/CommunicatorFactory.h>
#include <gvirtus/communicators/EndpointFactory.h>

#include <dlfcn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

using gvirtus::backend::Backend;
using gvirtus::backend::Devices;

namespace {
/**
 * Loads the CUDA libraries of a directory. The plugins, and the libraries that
 * they load later, then use these instead of others with the same name.
 */
void load_libraries(const std::string &directory, log4cplus::Logger &logger) {
    std::vector<std::string> pending;
    std::error_code error;
    for (const auto &entry : fs::directory_iterator(directory, error)) {
        const std::string name = entry.path().filename().string();
        const auto version = name.find(".so.");
        // By name of the interface (libcudnn.so.9), not every link to the same file.
        if (version == std::string::npos || name.find('.', version + 4) != std::string::npos) continue;
        for (const char *prefix : {"libcu", "libnpp", "libnvjpeg", "libnvJitLink"})
            if (name.compare(0, strlen(prefix), prefix) == 0 && name.compare(0, 11, "libcuda.so.") != 0) {
                pending.push_back(entry.path().string());
                break;
            }
    }
    if (error) LOG4CPLUS_ERROR(logger, "cuda_libraries: " << directory << ": " << error.message());
    std::sort(pending.begin(), pending.end());
    // They depend on each other in an order that only the loader knows.
    std::string reason;
    for (size_t left = pending.size() + 1; !pending.empty() && pending.size() < left;) {
        left = pending.size();
        pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const std::string &path) {
            const bool loaded = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL) != nullptr;
            if (loaded) LOG4CPLUS_INFO(logger, "Loaded " << path); else reason = dlerror();
            return loaded;
        }), pending.end());
    }
    if (!pending.empty()) LOG4CPLUS_WARN(logger, "cuda_libraries: " << pending.size() << " not loaded: " << reason);
}
}  // namespace

Backend::Backend(const std::string &file) {
    const fs::path path(file);
    // logger setup
    this->logger = log4cplus::Logger::getInstance(LOG4CPLUS_TEXT("Backend"));

    char *logLevel_envVar = getenv("GVIRTUS_LOGLEVEL");
    std::string logLevelString = (logLevel_envVar == nullptr ? std::string("") : std::string(logLevel_envVar));

    log4cplus::LogLevel logLevel = logLevelString.empty() ? log4cplus::INFO_LOG_LEVEL : std::stoi(logLevelString);
    this->logger.setLogLevel(logLevel);

    // json setup
    if (not (fs::exists(path) and fs::is_regular_file(path) and path.extension() == ".json")) {
        LOG4CPLUS_ERROR(logger, "✖ - " << fs::path(__FILE__).filename() << ":" << __LINE__ << ":" << " json path error: no such file.");
        exit(EXIT_FAILURE);
    }

    LOG4CPLUS_DEBUG(logger, "✓ - " << fs::path(__FILE__).filename() << ":" << __LINE__ << ":" << " Json file has been loaded.");

    // endpoints setup
    LOG4CPLUS_TRACE(logger, "🛈  - Initializing endpoints setup");

    _properties = common::JSON<Property>(file).parser();
    _children.reserve(_properties.endpoints());

    LOG4CPLUS_TRACE(logger, "🛈  - Got properties and reserved children array");

    if (_properties.endpoints() > 1) LOG4CPLUS_INFO(logger, "🛈  - Application serves on " << _properties.endpoints() << " several endpoint");

    for (const auto &directory : _properties.libraries()) load_libraries(directory, logger);

    const auto security = communicators::Security::Load(path);  // an error here must stop the server
    security.Check();
    if (!security.enabled())
        LOG4CPLUS_WARN(logger, "Connections are not authenticated: whoever reaches this server can run code on it. "
                               "See \"security\" in the configuration.");

    // An error here must stop the server too: clients would see GPUs that they should not.
    const int board = Devices::NewBoard();
    for (int i = 0; i < _properties.endpoints(); i++) {
        _properties.devices().at(i).Prepare(board);
        LOG4CPLUS_INFO(logger, "Endpoint " << i << ": " << _properties.devices().at(i).Description());
    }

    try {
        for (int i = 0; i < _properties.endpoints(); i++) {
            _children.push_back(
                    std::make_unique<Process>(
                            communicators::CommunicatorFactory::get_communicator(
                                    communicators::EndpointFactory::get_endpoint(file, i),
                                    _properties.secure()
                            ),
                            _properties.plugins().at(i), security, _properties.devices().at(i)
                    )
            );
        }
    }
    catch (const char * exc) {
        LOG4CPLUS_ERROR(logger, "🛈  - Exception during process setup: " << exc);
    }
    catch (std::string & exc) {
        LOG4CPLUS_ERROR(logger, "🛈  - Exception during process setup: " << exc);
    }
    catch (std::exception & exc) {
        LOG4CPLUS_ERROR(logger, "🛈  - Exception during process setup: " << exc.what());
    }


    LOG4CPLUS_INFO(logger, "🛈  - Backend Initialization is complete!");
}

namespace {
volatile sig_atomic_t stop_requested = 0;
void request_stop(int) { stop_requested = 1; }
}  // namespace

bool Backend::Start() {
    if (_children.empty()) {
        LOG4CPLUS_ERROR(logger, "No usable endpoint in the configuration.");
        return false;
    }

    // Block the stop signals while forking, so that none is lost between the
    // test of the flag and the wait below.
    sigset_t blocked, previous;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGINT);
    sigaddset(&blocked, SIGTERM);
    sigaddset(&blocked, SIGHUP);
    sigaddset(&blocked, SIGCHLD);
    sigprocmask(SIG_BLOCK, &blocked, &previous);
    struct sigaction action {};
    action.sa_handler = request_stop;
    for (int signal_number : {SIGINT, SIGTERM, SIGHUP}) sigaction(signal_number, &action, nullptr);
    action.sa_handler = [](int) {};
    sigaction(SIGCHLD, &action, nullptr);

    std::vector<pid_t> endpoints;
    for (auto &child : _children) {
        const pid_t pid = fork();
        if (pid == 0) {
            for (int signal_number : {SIGINT, SIGTERM, SIGHUP}) signal(signal_number, SIG_DFL);
            sigprocmask(SIG_SETMASK, &previous, nullptr);
            child->Start();
            _exit(EXIT_FAILURE);  // Start() returns only on failure
        }
        if (pid < 0)
            LOG4CPLUS_ERROR(logger, "fork: " << strerror(errno));
        else
            endpoints.push_back(pid);
    }

    while (!stop_requested && !endpoints.empty()) {
        int status;
        const pid_t pid = waitpid(-1, &status, WNOHANG);
        if (pid > 0) {
            endpoints.erase(std::remove(endpoints.begin(), endpoints.end(), pid), endpoints.end());
            LOG4CPLUS_ERROR(logger, "Endpoint process " << pid << " terminated.");
            continue;
        }
        sigsuspend(&previous);
    }
    const bool requested = stop_requested;
    for (const pid_t pid : endpoints) kill(pid, SIGTERM);
    for (const pid_t pid : endpoints) waitpid(pid, nullptr, 0);
    return requested;
}

void Backend::EventOccurred(std::string &event, void *object) {
    LOG4CPLUS_DEBUG(logger, "✓ - EventOccurred: " << event);
}
