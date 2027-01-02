#pragma once

#include <gvirtus/communicators/Buffer.h>

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace gvirtus::backend {
/**
 * The GPUs that the clients of an endpoint see.
 *
 * - Nothing in the configuration: those that the server sees.
 * - "each": those of a list, each as a device.
 * - "bond": one device. Each session, that is each client process, gets the GPU of the list with the fewest sessions,
 * and keeps it until it ends. As with bonded network adapters, what is shared out is the clients: one process never has
 *   more than one GPU, since where a kernel reads and writes is not known before it runs.
 *
 * In both cases the list can continue with GPUs of other machines, each with a server of its own. The client is told
 * where they are and talks to those servers directly: nothing passes through this one.
 *
 * CUDA reads the choice when it is initialised, which happens in the process of the session.
 */
class Devices {
 public:
    Devices() = default;
    /** The value of "devices" of an endpoint. Throws a string if it is not valid. */
    /** `endpoint` is the one of the same entry: other servers are reached in the same way, unless told otherwise. */
    explicit Devices(const nlohmann::json &configuration, const nlohmann::json &endpoint = {});

    /**
     * Finds the GPUs of the list among those that the server sees, and prepares what the sessions share. To be called
     * before the first fork(). Endpoints with the same `board` know about the sessions of each other. Throws a string.
     */
    void Prepare(int board);

    /** Called in the process of a session before CUDA is initialised. Throws a string, and then it must not be used. */
    void Expose();

    /** The answer to common::kServersRoutine, after Expose(). */
    void Describe(communicators::Buffer &reply) const;
    /** There are GPUs of other servers: this one may have none. */
    bool Elsewhere() const { return !mServers.empty(); }
    /** The GPU of this session, for the log. */
    const std::string &Chosen() const { return mChosen; }

    bool Bonded() const { return mMode == Mode::Bond; }
    std::string Description() const;

    /** A file in memory for Prepare(): who uses which GPU. */
    static int NewBoard();

 private:
    enum class Mode { Unchanged, Each, Bond };
    struct Server {
        std::string suite, protocol, address, port;
    };
    struct Remote {
        size_t server;  // in mServers
        unsigned number;
    };
    void AddServer(const nlohmann::json &entry, const nlohmann::json &endpoint);
    std::string NameOf(const Remote &remote) const;
    size_t Assign() const;

    Mode mMode = Mode::Unchanged;
    std::vector<std::string> mAsked;    // indices or UUIDs, as in the configuration
    std::vector<std::string> mVisible;  // the same, as CUDA_VISIBLE_DEVICES wants them
    bool mNone = false;                 // an empty list: only GPUs of other servers
    std::vector<Server> mServers;
    std::vector<Remote> mRemote;        // after those of this machine, in order
    int mBoard = -1;
    size_t mChoice = 0;  // of this session, among all
    std::string mChosen;
};
}  // namespace gvirtus::backend
