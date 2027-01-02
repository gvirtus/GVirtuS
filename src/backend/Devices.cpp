#include "gvirtus/backend/Devices.h"

#include <gvirtus/common/Session.h>
#include <gvirtus/communicators/Endpoint_Rdma.h>
#include <gvirtus/communicators/Endpoint_Tcp.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using gvirtus::backend::Devices;

namespace {
constexpr char kVariable[] = "CUDA_VISIBLE_DEVICES";

/**
 * The board is a file in memory whose content is not used, except for the last GPU given. A session that uses a GPU
 * holds the lock of one byte of the part of that GPU. The kernel releases the locks of a process when it ends, however
 * it ends: nothing is left behind by a session that crashes or is killed.
 */
constexpr off_t kTurn = 0;       // the lock of who is choosing, and eight bytes with the last choice
constexpr off_t kFirst = 4096;   // where the part of the first GPU begins
constexpr off_t kMost = 65536;   // sessions of a GPU
constexpr std::uint64_t kParts = 1 << 24;

/** The same GPU has the same part for all endpoints: a name is its own address. Equal parts would only count together.
 */
off_t part_of(const std::string &name) {
    std::uint64_t hash = 14695981039346656037u;
    for (const unsigned char c : name) hash = (hash ^ c) * 1099511628211u;
    return kFirst + static_cast<off_t>(hash % kParts) * kMost;
}

/** Locks or unlocks a byte. Who holds kTurn makes a few system calls and then releases it, hence the wait is short. */
void lock(int board, short type, off_t byte) {
    struct flock request {};
    request.l_type = type;
    request.l_whence = SEEK_SET;
    request.l_start = byte;
    request.l_len = 1;
    while (fcntl(board, F_SETLKW, &request) != 0)
        if (errno != EINTR) throw "devices: " + std::string(strerror(errno));
}

/** Sessions that hold a byte of this part. `free` is the first byte that nobody holds, or -1. */
int count(int board, off_t part, off_t &free) {
    int sessions = 0;
    free = -1;
    for (off_t at = part; at < part + kMost;) {
        struct flock request {};
        request.l_type = F_WRLCK;
        request.l_whence = SEEK_SET;
        request.l_start = at;
        request.l_len = 1;
        if (fcntl(board, F_GETLK, &request) != 0) throw "devices: " + std::string(strerror(errno));
        if (request.l_type != F_UNLCK) {
            sessions++;
            at++;
            continue;
        }
        if (free < 0) free = at;
        request.l_type = F_WRLCK;  // is there any other after this?
        request.l_start = at;
        request.l_len = part + kMost - at;
        if (fcntl(board, F_GETLK, &request) != 0) throw "devices: " + std::string(strerror(errno));
        if (request.l_type == F_UNLCK) break;
        at = std::max(at + 1, static_cast<off_t>(request.l_start));
    }
    return sessions;
}

std::vector<std::string> split(const std::string &text) {
    std::vector<std::string> parts;
    for (size_t start = 0; start <= text.size();) {
        const size_t end = std::min(text.find(',', start), text.size());
        std::string part = text.substr(start, end - start);
        part.erase(std::remove(part.begin(), part.end(), ' '), part.end());
        if (!part.empty()) parts.push_back(part);
        start = end + 1;
    }
    return parts;
}

std::string join(const std::vector<std::string> &parts) {
    std::string text;
    for (const auto &part : parts) text += (text.empty() ? "" : ",") + part;
    return text;
}

bool is_index(const std::string &name) {
    return !name.empty() && name.size() < 6 && name.find_first_not_of("0123456789") == std::string::npos;
}

/** GPUs of this machine, or 0 if they cannot be counted without CUDA, as on WSL. */
size_t installed() {
    size_t number = 0;
    struct stat status;
    while (stat(("/dev/nvidia" + std::to_string(number)).c_str(), &status) == 0) number++;
    return number;
}
}  // namespace

void Devices::AddServer(const nlohmann::json &entry, const nlohmann::json &endpoint) {
    if (!entry.is_object()) throw std::string("devices: \"remote\" must be a list of objects");
    const auto text = [&](const char *key) {
        const auto value = entry.contains(key) ? entry.at(key) : endpoint.is_object() && endpoint.contains(key) ?
                           endpoint.at(key) : nlohmann::json();
        if (value.is_number_unsigned()) return value.dump();
        if (!value.is_string()) throw std::string("devices: a remote server needs a \"") + key + "\"";
        return value.get<std::string>();
    };
    for (const auto &item : entry.items())
        if (item.key() != "server_address" && item.key() != "port" && item.key() != "suite" &&
            item.key() != "protocol" && item.key() != "gpus")
            throw "devices: unknown key \"" + item.key() + "\" in \"remote\"";
    if (!entry.contains("server_address") || !entry.contains("port"))
        throw std::string("devices: a remote server needs \"server_address\" and \"port\"");
    const Server server{text("suite"), text("protocol"), text("server_address"), text("port")};
    // As for an endpoint: the same checks, which throw.
    if (server.suite == "tcp/ip")
        communicators::Endpoint_Tcp(server.suite, server.protocol, server.address, server.port);
    else if (server.suite == "infiniband-rdma" || server.suite == "ucx")
        communicators::Endpoint_Rdma(server.suite, server.protocol, server.address, server.port);
    else
        throw "devices: unknown suite \"" + server.suite + "\" in \"remote\"";
    if (mServers.size() + 1 >= common::kServersLimit) throw std::string("devices: too many remote servers");

    // The number is written here because that server may not have started yet, and because nobody else would notice if
    // it changed: the numbers of the devices that follow would change with it.
    std::vector<unsigned> numbers;
    const auto gpus = entry.find("gpus");
    if (gpus != entry.end() && gpus->is_number_unsigned() && gpus->get<std::uint64_t>() <= common::kDevicesLimit)
        for (unsigned i = 0; i < gpus->get<unsigned>(); i++) numbers.push_back(i);
    else if (gpus != entry.end() && gpus->is_array())
        for (const auto &gpu : *gpus) {
            if (!gpu.is_number_unsigned() || gpu.get<std::uint64_t>() >= common::kDevicesLimit)
                throw "devices: " + gpu.dump() + " is not the number of a device of " + server.address;
            if (std::find(numbers.begin(), numbers.end(), gpu.get<unsigned>()) != numbers.end())
                throw "devices: " + gpu.dump() + " of " + server.address + " appears twice";
            numbers.push_back(gpu.get<unsigned>());
        }
    if (numbers.empty())
        throw "devices: write how many GPUs " + server.address + " has, or which ones to use, in \"gpus\"";
    for (const auto &other : mServers)
        if (other.address == server.address && other.port == server.port)
            throw "devices: " + server.address + ":" + server.port + " appears twice";
    mServers.push_back(server);
    for (const unsigned number : numbers) mRemote.push_back({mServers.size() - 1, number});
}

std::string Devices::NameOf(const Remote &remote) const {
    const Server &server = mServers[remote.server];
    return server.address + ":" + server.port + "/" + std::to_string(remote.number);
}

Devices::Devices(const nlohmann::json &configuration, const nlohmann::json &endpoint) {
    if (!configuration.is_object()) throw std::string("devices: an object is expected, as {\"expose\": \"bond\"}");
    for (const auto &item : configuration.items())
        if (item.key() != "expose" && item.key() != "gpus" && item.key() != "remote")
            throw "devices: unknown key \"" + item.key() + "\"";
    const auto expose = configuration.find("expose");
    if (expose != configuration.end() && *expose == "each")
        mMode = Mode::Each;
    else if (expose != configuration.end() && *expose == "bond")
        mMode = Mode::Bond;
    else
        throw std::string("devices: \"expose\" must be \"each\" or \"bond\"");
    if (const auto remote = configuration.find("remote"); remote != configuration.end()) {
        if (!remote->is_array() || remote->empty()) throw std::string("devices: \"remote\" must be a list of servers");
        for (const auto &entry : *remote) AddServer(entry, endpoint);
    }
    const auto gpus = configuration.find("gpus");
    if (gpus == configuration.end()) return;
    if (!gpus->is_array() || (gpus->empty() && mServers.empty()))
        throw std::string("devices: \"gpus\" must be a list of indices or UUIDs");
    mNone = gpus->empty();
    for (const auto &gpu : *gpus) {
        std::string name;
        if (gpu.is_number_unsigned())
            name = std::to_string(gpu.get<std::uint64_t>());
        else if (gpu.is_string())
            name = gpu.get<std::string>();
        // A comma would make two of one, and an index too long is not an index.
        if (!is_index(name) && name.compare(0, 4, "GPU-") != 0 && name.compare(0, 4, "MIG-") != 0)
            throw "devices: " + gpu.dump() + " is not an index or a UUID";
        if (name.find_first_of(", ") != std::string::npos) throw "devices: " + gpu.dump() + " is not one GPU";
        if (std::find(mAsked.begin(), mAsked.end(), name) != mAsked.end()) throw "devices: " + name + " appears twice";
        mAsked.push_back(name);
    }
}

void Devices::Prepare(int board) {
    if (mMode == Mode::Unchanged) return;
    mBoard = board;
    if (mNone) return;
    const char *value = getenv(kVariable);
    if (value != nullptr) {
        // A scheduler, or who started the server, allows only these: an index refers to them, as in any CUDA program.
        const auto allowed = split(value);
        mVisible.clear();
        for (const auto &name : mAsked) {
            if (!is_index(name)) {
                if (std::find(allowed.begin(), allowed.end(), name) == allowed.end())
                    throw "devices: " + name + " is not in " + kVariable;
                mVisible.push_back(name);
            } else if (std::stoul(name) < allowed.size()) {
                mVisible.push_back(allowed[std::stoul(name)]);
            } else {
                throw "devices: there is no GPU " + name + " in " + kVariable + "=" + value;
            }
        }
        if (mAsked.empty()) mVisible = allowed;
    } else {
        mVisible = mAsked;
        const size_t number = installed();
        if (mAsked.empty())
            for (size_t i = 0; i < number; i++) mVisible.push_back(std::to_string(i));
        for (const auto &name : mVisible)
            if (number > 0 && is_index(name) && std::stoul(name) >= number)
                throw "devices: there is no GPU " + name + " in this machine, which has " + std::to_string(number);
    }
    if (mVisible.empty()) throw std::string("devices: no GPU. Write which ones in \"gpus\"");
}

int Devices::NewBoard() {
    const int board = memfd_create("gvirtus-devices", MFD_CLOEXEC);
    if (board < 0) throw "devices: " + std::string(strerror(errno));
    return board;
}

size_t Devices::Assign() const {
    std::vector<std::string> names = mVisible;
    for (const auto &remote : mRemote) names.push_back(NameOf(remote));
    lock(mBoard, F_WRLCK, kTurn);
    // In turn among the equals: a program that ends before the next starts would otherwise always get the first GPU.
    std::uint64_t last = 0;
    if (pread(mBoard, &last, sizeof(last), kTurn) != sizeof(last)) last = names.size() - 1;
    size_t best = 0;
    int fewest = -1;
    off_t place = -1;
    for (size_t i = 1; i <= names.size(); i++) {
        const size_t candidate = (last + i) % names.size();
        off_t free;
        const int sessions = count(mBoard, part_of(names[candidate]), free);
        if (free < 0 || (fewest >= 0 && sessions >= fewest)) continue;
        best = candidate;
        fewest = sessions;
        place = free;
    }
    if (fewest < 0) throw std::string("devices: too many sessions");  // the process ends, and with it the lock
    lock(mBoard, F_WRLCK, place);
    last = best;
    if (pwrite(mBoard, &last, sizeof(last), kTurn) != sizeof(last)) throw "devices: " + std::string(strerror(errno));
    lock(mBoard, F_UNLCK, kTurn);
    return best;
}

void Devices::Expose() {
    if (mMode == Mode::Unchanged) return;
    std::string value = join(mVisible);
    if (mMode == Mode::Bond) {
        mChoice = Assign();
        // With an empty value CUDA sees none: this session only holds the place of a GPU that is elsewhere.
        value = mChoice < mVisible.size() ? mVisible[mChoice] : "";
        mChosen = mChoice < mVisible.size() ? value : NameOf(mRemote[mChoice - mVisible.size()]);
    }
    if (setenv(kVariable, value.c_str(), 1) != 0) throw "devices: " + std::string(strerror(errno));
}

void Devices::Describe(communicators::Buffer &reply) const {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> devices;  // server, number there
    if (Elsewhere()) {
        for (size_t i = 0; i < mVisible.size(); i++) devices.emplace_back(0, i);
        for (const auto &remote : mRemote) devices.emplace_back(remote.server + 1, remote.number);
    }
    if (Elsewhere() && mMode == Mode::Bond) {
        devices = {devices.at(mChoice)};
        if (devices[0].first == 0) devices[0].second = 0;  // the only one that CUDA sees here
    }
    // Who gets a GPU of this machine has no reason to know about the others.
    const bool local = devices.empty() || (mMode == Mode::Bond && devices[0].first == 0);
    reply.Add<std::uint32_t>(local ? 0 : mServers.size());
    if (!local)
        for (const auto &server : mServers)
            for (const auto &text : {server.suite, server.protocol, server.address, server.port})
                reply.AddString(text.c_str());
    reply.Add<std::uint32_t>(local ? 0 : devices.size());
    if (!local)
        for (const auto &device : devices) {
            reply.Add<std::uint32_t>(device.first);
            reply.Add<std::uint32_t>(device.second);
        }
}

std::string Devices::Description() const {
    auto names = mVisible;
    for (const auto &remote : mRemote) names.push_back(NameOf(remote));
    switch (mMode) {
        case Mode::Each: return "each of the GPUs " + join(names) + " is a device";
        case Mode::Bond: return "the GPUs " + join(names) + " are one device, each client process uses one of them";
        default: return "all the GPUs that the server sees";
    }
}
