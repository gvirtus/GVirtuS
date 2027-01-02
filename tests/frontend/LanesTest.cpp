/**
 * Large copies on several connections: both sides in this process, with sockets between them and an array instead of
 * the device. The order of the parts, the speed of the lanes and what fails change at each turn.
 */
#include <gvirtus/backend/Transfer.h>
#include <gvirtus/common/Wire.h>

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../../src/communicators/tcp/TcpCommunicator.h"
#include "../../src/frontend/Lanes.h"

using gvirtus::backend::Transfer;
using gvirtus::common::LaneHeader;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::TcpCommunicator;
namespace lanes = gvirtus::frontend::lanes;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);     \
            abort();                                                            \
        }                                                                       \
    } while (0)

namespace {
enum class Fault { None, Lane, Device, Client };
std::atomic<Fault> fault{Fault::None};
std::atomic<long> budget{0};  // bytes after which a lane is cut
std::atomic<int> opened{0}, ended{0}, refused{0};
std::atomic<bool> jitter{false};

/** The end of the server, which may be slow or break. */
class Unreliable : public TcpCommunicator {
 public:
    explicit Unreliable(int fd) : TcpCommunicator(fd, "test") {}
    size_t Read(char *buffer, size_t size) override {
        Act(size);
        return TcpCommunicator::Read(buffer, size);
    }
    size_t Write(const char *buffer, size_t size) override {
        Act(size);
        return TcpCommunicator::Write(buffer, size);
    }

 private:
    void Act(size_t size) {
        static thread_local std::minstd_rand random(static_cast<unsigned>(opened.load()));
        if (jitter && random() % 8 == 0) std::this_thread::sleep_for(std::chrono::microseconds(random() % 2000));
        if (fault == Fault::Lane && (budget -= static_cast<long>(size)) < 0) throw std::string("cut");
    }
};

std::shared_ptr<Communicator> open_lane() {
    int ends[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, ends) == 0);
    opened++;
    std::thread([fd = ends[1]] {
        Unreliable lane(fd);
        try {
            Transfer::Serve(lane);
        } catch (const std::string &) {
            refused++;
        }
        ended++;
    }).detach();
    return std::make_shared<TcpCommunicator>(ends[0], "test");
}

std::vector<std::shared_ptr<Communicator>> open_lanes(unsigned count) {
    std::vector<std::shared_ptr<Communicator>> result;
    while (result.size() < count) result.push_back(open_lane());
    return result;
}

std::atomic<bool> client_alive{true};

/** What the thread of the request does in the server. Returns the error of the "device", or -1 if it gave up. */
int serve(std::uint64_t number, std::vector<char> &device, bool to_device, std::uint32_t part, int blocks) {
    std::vector<char> memory(static_cast<size_t>(part) * blocks);
    std::vector<char *> ring;
    std::vector<int> free;
    for (int i = 0; i < blocks; i++) {
        ring.push_back(memory.data() + static_cast<size_t>(part) * i);
        free.push_back(i);
    }
    const auto transfer = Transfer::Begin(number, device.size(), to_device, ring, free, part,
                                          [] { return client_alive.load(); });
    int error = 0;
    try {
        size_t done = 0;
        if (to_device) {
            Transfer::Block block;
            while (transfer->Arrived(block)) {
                if (fault == Fault::Device && done > device.size() / 2 && error == 0) {
                    error = 7;
                    transfer->Fail();
                }
                if (block.index >= 0 && error == 0) memcpy(device.data() + block.offset, ring[block.index], block.size);
                transfer->Release(block.index);
                done += block.size;
            }
        } else {
            while (done < device.size()) {
                if (fault == Fault::Device && done > device.size() / 2) {
                    error = 7;
                    transfer->Fail();
                    break;
                }
                const int index = transfer->Free(true);
                if (index < 0) throw std::string("a lane failed");
                const size_t size = std::min<size_t>(part, device.size() - done);
                memcpy(ring[index], device.data() + done, size);
                transfer->Ready({index, done, size});
                done += size;
            }
        }
    } catch (const std::string &) {
        transfer->Fail();
        error = -1;
    }
    transfer->Finish();
    return error;
}

/** One copy. Returns false if it could not use the lanes. */
bool copy(size_t size, bool to_device, int blocks, unsigned seed, bool regular = false) {
    lanes::Turn turn;
    if (!lanes::Turn::Take(turn, size)) return false;
    std::vector<char> from(size), to(size, 0);
    std::minstd_rand random(seed);
    for (size_t i = 0; i + 4 <= size; i += 4) {
        const auto value = static_cast<std::uint32_t>(regular ? i / 64 : random());
        memcpy(&from[i], &value, 4);
    }
    std::vector<char> &host = to_device ? from : to, &device = to_device ? to : from;
    int error = 0;
    client_alive = true;
    std::thread server([&] { error = serve(turn.transfer(), device, to_device, turn.part(), blocks); });
    size_t moved = 0;
    bool thrown = false;
    try {
        moved = turn.Move(host.data(), size, to_device);
    } catch (const std::string &) {
        thrown = true;
        client_alive = false;  // the connection of the request is closed
    }
    server.join();
    switch (fault) {
        case Fault::None:
            CHECK(!thrown && error == 0 && moved == size && from == to);
            break;
        case Fault::Device:
            CHECK(!thrown && error == 7 && (to_device ? moved == size : moved < size));
            break;
        default:
            CHECK(thrown);
    }
    return true;
}
}  // namespace

int main() {
    alarm(100);
    lanes::Configure([](int, unsigned count) { return open_lanes(count); });
    constexpr size_t kMega = size_t{1} << 20;

    // Without a number from the user, the lanes wait for copies that repay the opening. In a process of its own, since
    // the variable is read once.
    if (const pid_t child = fork(); child == 0) {
        alarm(20);
        unsetenv("GVIRTUS_LANES");
        if (std::thread::hardware_concurrency() < 4) _exit(0);  // no lanes by default
        lanes::SetLimit(0, 16, 4, 4 * kMega, false, 20 * kMega);
        if (copy(8 * kMega, true, 8, 1) || copy(kMega, true, 8, 1) || copy(8 * kMega, false, 8, 1)) _exit(1);
        if (opened != 0) _exit(2);
        _exit(copy(4 * kMega, true, 8, 1) && copy(4 * kMega, false, 8, 2) && opened >= 2 ? 0 : 3);
    } else {
        int status = -1;
        CHECK(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    setenv("GVIRTUS_LANES", "4", 1);

    // Nothing is opened before the server says that it can, nor for a small copy.
    CHECK(!copy(8 * kMega, true, 8, 1));
    lanes::SetLimit(0, 16);
    CHECK(!copy(kMega, true, 8, 1));
    CHECK(opened == 0);

    // A lane is cut in the middle: the copy fails on both sides, and the next ones do without lanes. The lanes of a
    // process are opened once, so each case has a process of its own, started before this one makes a copy.
    for (int i = 0; i < 6; i++) {
        const pid_t child = fork();
        if (child == 0) {
            alarm(20);
            fault = Fault::Lane;
            budget = static_cast<long>(kMega) * (2 + 5 * i) + 100 * i;
            if (!copy(40 * kMega, i % 2 == 0, 4, 1)) _exit(1);
            fault = Fault::None;
            _exit(copy(40 * kMega, i % 2 == 0, 4, 2) ? 2 : 0);
        }
        int status = -1;
        CHECK(waitpid(child, &status, 0) == child);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }

    unsigned seed = 1;
    for (const bool slow : {false, true}) {
        jitter = slow;
        for (const size_t size : {4 * kMega, 5 * kMega + 1, 16 * kMega - 3, 33 * kMega + 4096})
            for (const int blocks : {1, 3, 16})
                for (const bool to_device : {true, false}) CHECK(copy(size, to_device, blocks, seed++));
    }
    CHECK(opened == 4);

    // Packed, when the content allows it.
    lanes::SetLimit(0, 16, 4, 4 * kMega, true);
    for (const size_t size : {4 * kMega, 21 * kMega + 5})
        for (const bool to_device : {true, false})
            for (const bool regular : {true, false}) CHECK(copy(size, to_device, 3, seed++, regular));

    // Many threads: some find the lanes busy, and use their own connection. Nobody waits for ever.
    std::atomic<int> by_lanes{0}, alone{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < 6; t++)
        pool.emplace_back([&, t] {
            for (int i = 0; i < 6; i++) copy((4 + i) * kMega + t, (i + t) % 2 == 0, 5, 100 * t + i) ? by_lanes++ : alone++;
        });
    for (auto &t : pool) t.join();
    CHECK(by_lanes > 0 && by_lanes + alone == 36);

    // The device refuses: the lanes remain in step for the next copy.
    for (int i = 0; i < 4; i++) {
        fault = Fault::Device;
        CHECK(copy(20 * kMega, i % 2 == 0, 4, seed++));
        fault = Fault::None;
        CHECK(copy(9 * kMega, i % 2 == 0, 4, seed++));
    }

    // Who sends nonsense loses the connection, and nothing else.
    for (int kind = 0; kind < 5; kind++) {
        const int before = ended, wrong = refused;
        auto lane = open_lane();
        LaneHeader header = LaneHeader::Make(LaneHeader::Part, 1, 0, 100);  // number 1 has ended
        if (kind == 1) header.size ^= 1;                                     // the checksum does not match
        if (kind == 2) memset(&header, 0xff, sizeof(header));
        if (kind == 3) header = LaneHeader::Make(static_cast<LaneHeader::Kind>(9), 1);
        if (kind == 4) header = LaneHeader::Make(LaneHeader::Part, 1, 0, 100, 0xffffffff);
        lane->Write(reinterpret_cast<const char *>(&header), sizeof(header));
        lane->Sync();
        while (ended == before) std::this_thread::yield();
        CHECK(refused == wrong + 1);
    }
    jitter = false;
    CHECK(copy(8 * kMega, false, 4, seed));
    puts("lanes: ok");
    return 0;
}
