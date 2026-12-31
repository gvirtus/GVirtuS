#include "gvirtus/backend/Process.h"

#include <signal.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>

#include "Session.h"

using gvirtus::backend::Process;
using gvirtus::common::LD_Lib;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::Endpoint;

extern std::string getEnvVar(std::string const &key);

Process::Process(std::shared_ptr<LD_Lib<Communicator, std::shared_ptr<Endpoint>>> communicator,
                 std::vector<std::string> &plugins, const communicators::Security &security)
    : Observable(), mSecurity(security) {
    logger = log4cplus::Logger::getInstance(LOG4CPLUS_TEXT("Process"));
    const std::string level = getEnvVar("GVIRTUS_LOGLEVEL");
    logger.setLogLevel(level.empty() ? log4cplus::INFO_LOG_LEVEL : std::stoi(level));
    _communicator = communicator;
    mPlugins = plugins;
}

void Process::LoadHandlers() {
    std::string home = getEnvVar("GVIRTUS_HOME");
#ifdef GVIRTUS_HOME
    if (home.empty()) home = GVIRTUS_HOME;
#endif
    for (const auto &plugin : mPlugins) {
        const std::string path = home + "/lib/libgvirtus-plugin-" + plugin + ".so";
        try {
            auto library = std::make_shared<LD_Lib<Handler>>(path, "create_t");
            library->build_obj();
            _handlers.push_back(library);
            LOG4CPLUS_INFO(logger, "Loaded plugin " << plugin);
        } catch (const std::string &e) {
            LOG4CPLUS_ERROR(logger, "Plugin " << plugin << ": " << e);
        }
    }
}

void Process::RunSession(Communicator *client) {
    // From here on this process belongs to one client. It must be the first one
    // to initialise CUDA, because CUDA does not survive a fork().
    signal(SIGCHLD, SIG_DFL);
    signal(SIGINT, SIG_IGN);  // Ctrl-C on the server must not corrupt running clients
    const int server = getppid();
    LOG4CPLUS_DEBUG(logger, "[Process " << getpid() << "] Session started");
    Session session(_handlers, *_communicator->obj_ptr(), server, mSecurity, logger);
    session.Run(std::unique_ptr<Communicator>(client));
    LOG4CPLUS_DEBUG(logger, "[Process " << getpid() << "] Session ended");
    // Skip static destructors: the driver reclaims every resource of the client
    // when the process ends, whatever state the client left behind.
    _exit(EXIT_SUCCESS);
}

/** Transports backed by a descriptor: accept here, serve in a child. */
void Process::ServeDescriptors() {
    auto listener = _communicator->obj_ptr();
    listener->Serve();
    LOG4CPLUS_INFO(logger, "[Process " << getpid() << "] Accepting connections");
    for (;;) {
        std::unique_ptr<Communicator> client;
        try {
            client.reset(const_cast<Communicator *>(listener->Accept()));
        } catch (const std::string &e) {
            // For example EMFILE: transient, and never a reason to stop serving.
            LOG4CPLUS_ERROR(logger, e);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        const pid_t pid = fork();
        if (pid == 0) {
            listener->StopListening();
            RunSession(client.release());
        }
        if (pid < 0) LOG4CPLUS_ERROR(logger, "fork: " << strerror(errno));
        client->StopListening();  // the child owns the connection
        if (pid < 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

/**
 * Transports whose connections cannot cross a fork(), such as RDMA queue pairs.
 * A child listens, accepts exactly one client, releases the address and signals
 * the parent, which starts the next child. A client that connects in between is
 * refused and tries again.
 */
void Process::ServeByReplacement() {
    int failures = 0;
    for (;;) {
        int ready[2];
        if (pipe(ready) != 0) throw "pipe: " + std::string(strerror(errno));
        const pid_t pid = fork();
        if (pid < 0) throw "fork: " + std::string(strerror(errno));
        if (pid == 0) {
            close(ready[0]);
#ifdef __linux__
            prctl(PR_SET_PDEATHSIG, SIGTERM);  // do not keep listening for a dead server
#endif
            try {
                auto listener = _communicator->obj_ptr();
                listener->Serve();
                if (write(ready[1], "L", 1) != 1) _exit(EXIT_FAILURE);
                auto *client = const_cast<Communicator *>(listener->Accept());
                listener->StopListening();
                close(ready[1]);
#ifdef __linux__
                prctl(PR_SET_PDEATHSIG, 0);  // an established session may outlive it
#endif
                RunSession(client);
            } catch (const std::string &e) {
                LOG4CPLUS_ERROR(logger, "[Process " << getpid() << "] " << e);
            }
            _exit(EXIT_FAILURE);
        }
        close(ready[1]);
        char byte;
        ssize_t count;
        bool listening = false;
        while ((count = read(ready[0], &byte, 1)) != 0) {
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) break;
            listening = true;
        }
        close(ready[0]);
        failures = listening ? 0 : failures + 1;
        if (failures >= 50) throw std::string("cannot listen on the configured endpoint");
        if (failures > 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

void Process::Start() {
    LoadHandlers();
    if (_handlers.empty()) {
        LOG4CPLUS_ERROR(logger, "No plugin could be loaded: nothing to serve.");
        return;
    }
    signal(SIGCHLD, SIG_IGN);  // sessions are reaped by the kernel
    try {
        if (_communicator->obj_ptr()->to_string() == "rdmacommunicator")
            ServeByReplacement();
        else
            ServeDescriptors();
    } catch (const std::string &e) {
        LOG4CPLUS_ERROR(logger, "[Process " << getpid() << "] " << e);
    }
}

Process::~Process() {
    _communicator.reset();
    _handlers.clear();
    mPlugins.clear();
}
