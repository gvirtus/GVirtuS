#include "gvirtus/backend/Process.h"

#include <signal.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <thread>

#include "Session.h"

using gvirtus::backend::Devices;
using gvirtus::backend::Process;
using gvirtus::common::LD_Lib;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::Endpoint;

extern std::string getEnvVar(std::string const &key);

namespace {
using Clock = std::chrono::steady_clock;

constexpr char kCrowded[] = "Too many connections without a session: the oldest was closed";

void pause(int milliseconds) { std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds)); }

/**
 * The processes whose client has not yet shown the right to be here. Anybody can cause one, so their number is limited:
 * beyond it, the oldest makes room. Each holds the writing end of a pipe, and closes it when its client is accepted.
 */
class Newcomers {
 public:
    void Add(pid_t pid, int fd) { mAll.push_back({pid, fd, Clock::now()}); }

    /** Returns when there is room for one more, soon in any case. True if one had to be ended. */
    bool MakeRoom() {
        for (int wait = 0;;) {
            std::vector<pollfd> state;
            for (const One &one : mAll) state.push_back({one.fd, POLLIN, 0});
            if (::poll(state.data(), state.size(), wait) > 0) {
                std::deque<One> left;
                for (size_t i = 0; i < state.size(); i++)
                    if (state[i].revents != 0)
                        close(mAll[i].fd);
                    else
                        left.push_back(mAll[i]);
                mAll.swap(left);
            }
            if (mAll.size() < kMost) return false;
            const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - mAll.front().since);
            if (age.count() >= kGrace) {
                kill(mAll.front().pid, SIGKILL);  // it has the pipe, hence it exists
                close(mAll.front().fd);
                mAll.pop_front();
                return true;
            }
            wait = kGrace - static_cast<int>(age.count());
        }
    }

    /** In a new process, which has nothing to do with the others. */
    void Forget() {
        for (const One &one : mAll) close(one.fd);
        mAll.clear();
    }

 private:
    static constexpr size_t kMost = 128;
    static constexpr int kGrace = 1000;  // milliseconds that an honest client may need on a busy machine
    struct One {
        pid_t pid;
        int fd;
        Clock::time_point since;
    };
    std::deque<One> mAll;
} newcomers;
}  // namespace

Process::Process(std::shared_ptr<LD_Lib<Communicator, std::shared_ptr<Endpoint>>> communicator,
                 std::vector<std::string> &plugins, const communicators::Security &security, const Devices &devices)
    : Observable(), mSecurity(security), mDevices(devices) {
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

void Process::RunSession(Communicator *client, int settled) {
    // From here on this process belongs to one client. It must be the first one
    // to initialise CUDA, because CUDA does not survive a fork().
    signal(SIGCHLD, SIG_DFL);
    signal(SIGINT, SIG_IGN);  // Ctrl-C on the server must not corrupt running clients
    const int server = getppid();
    LOG4CPLUS_DEBUG(logger, "[Process " << getpid() << "] Session started");
    Session session(_handlers, *_communicator->obj_ptr(), server, mSecurity, logger, [this, settled] {
        close(settled);
        mDevices.Expose();  // only now: a stranger must not take the place of a client
        if (mDevices.Bonded())
            LOG4CPLUS_INFO(logger, "[Process " << getpid() << "] Session on GPU " << mDevices.Chosen());
    }, [this](communicators::Buffer &reply) { mDevices.Describe(reply); });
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
            pause(100);
            continue;
        }
        if (newcomers.MakeRoom()) LOG4CPLUS_WARN(logger, kCrowded);
        int settled[2];
        if (pipe2(settled, O_CLOEXEC) != 0) {
            LOG4CPLUS_ERROR(logger, "pipe: " << strerror(errno));
            pause(100);
            continue;
        }
        const pid_t pid = fork();
        if (pid == 0) {
            newcomers.Forget();
            close(settled[0]);
            listener->StopListening();
            RunSession(client.release(), settled[1]);
        }
        const std::string error = pid < 0 ? strerror(errno) : "";
        close(settled[1]);
        client->StopListening();  // the child owns the connection
        if (pid > 0) {
            newcomers.Add(pid, settled[0]);
        } else {
            close(settled[0]);
            LOG4CPLUS_ERROR(logger, "fork: " << error);
            pause(100);
        }
    }
}

/**
 * Transports whose connections cannot cross a fork(), such as RDMA queue pairs.
 * A child listens, accepts exactly one client, releases the address and signals
 * the parent, which starts the next child. A client that connects in between is
 * refused and tries again.
 */
void Process::ServeByReplacement() {
    bool served = false;
    int failures = 0;
    for (;;) {
        if (newcomers.MakeRoom()) LOG4CPLUS_WARN(logger, kCrowded);
        int ready[2] = {-1, -1}, settled[2] = {-1, -1};
        pid_t pid = -1;
        if (pipe2(ready, O_CLOEXEC) == 0 && pipe2(settled, O_CLOEXEC) == 0) pid = fork();
        if (pid < 0) {
            // No processes or files left, perhaps because of strangers: it passes, and must not stop the service.
            LOG4CPLUS_ERROR(logger, "Cannot prepare for the next client: " << strerror(errno));
            for (const int fd : {ready[0], ready[1], settled[0], settled[1]})
                if (fd >= 0) close(fd);
            pause(200);
            continue;
        }
        if (pid == 0) {
            newcomers.Forget();
            close(ready[0]);
            close(settled[0]);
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
                RunSession(client, settled[1]);
            } catch (const std::string &e) {
                LOG4CPLUS_ERROR(logger, "[Process " << getpid() << "] " << e);
            }
            _exit(EXIT_FAILURE);
        }
        close(ready[1]);
        close(settled[1]);
        char byte;
        ssize_t count;
        bool listening = false;
        while ((count = read(ready[0], &byte, 1)) != 0) {
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) break;
            listening = true;
        }
        close(ready[0]);
        newcomers.Add(pid, settled[0]);
        served = served || listening;
        failures = listening ? 0 : failures + 1;
        // At the start it is a mistake in the configuration. Later it is a shortage, which may pass.
        if (!served && failures >= 50) throw std::string("cannot listen on the configured endpoint");
        if (failures > 0) pause(failures < 50 ? 100 : 1000);
    }
}

void Process::Start() {
    LoadHandlers();
    if (_handlers.empty() && !mDevices.Elsewhere()) {
        LOG4CPLUS_ERROR(logger, "No plugin could be loaded: nothing to serve.");
        return;
    }
    signal(SIGCHLD, SIG_IGN);  // sessions are reaped by the kernel
    try {
        if (!_communicator->obj_ptr()->Inheritable())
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
