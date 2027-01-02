/** Which GPUs the sessions of an endpoint get. No GPU is needed: only the environment of the processes is examined. */
#include <gvirtus/backend/Devices.h>
#include <gvirtus/communicators/Buffer.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using gvirtus::backend::Devices;
using nlohmann::json;

namespace {
int failures = 0;
void check(bool condition, const char *what) {
    printf("%s  %s\n", condition ? "ok    " : "FAILED", what);
    fflush(stdout);
    if (!condition) failures++;
}

/** A session: it says what it sees, and lives until it is ended. */
struct One {
    pid_t pid;
    std::string gpu;
};
One start(Devices devices) {
    int answer[2];
    if (pipe(answer) != 0) abort();
    const pid_t pid = fork();
    if (pid == 0) {
        std::string text;
        try {
            devices.Expose();
            text = getenv("CUDA_VISIBLE_DEVICES") == nullptr ? "unset" : getenv("CUDA_VISIBLE_DEVICES");
        } catch (const std::string &e) {
            text = e;
        }
        if (write(answer[1], text.data(), text.size()) < 0) _exit(1);
        close(answer[1]);
        for (;;) pause();
    }
    close(answer[1]);
    std::string text;
    char c;
    while (read(answer[0], &c, 1) == 1) text += c;
    close(answer[0]);
    return {pid, text};
}
void end(const One &one) {
    kill(one.pid, SIGKILL);
    waitpid(one.pid, nullptr, 0);
}

std::string refusal(const char *text) {
    try {
        Devices devices(json::parse(text));
        devices.Prepare(Devices::NewBoard());
    } catch (const std::string &e) {
        return e;
    }
    return "";
}
Devices make(const char *text, int board) {
    Devices devices(json::parse(text));
    devices.Prepare(board);
    return devices;
}

const json kEndpoint =
    json::parse(R"({"suite": "tcp/ip", "protocol": "tcp", "server_address": "127.0.0.1", "port": "9999"})");
Devices with_remote(const char *text, int board) {
    Devices devices(json::parse(text), kEndpoint);
    devices.Prepare(board);
    return devices;
}
/** What the client is told, as text: the ports of the other servers, then server:number of each device. */
std::string told(Devices devices) {
    devices.Expose();
    gvirtus::communicators::Buffer reply;
    devices.Describe(reply);
    std::string text;
    for (auto n = reply.Get<std::uint32_t>(); n > 0; n--) {
        std::string place;
        for (int i = 0; i < 4; i++) place = reply.AssignString();
        text += place + " ";
    }
    text += "|";
    for (auto n = reply.Get<std::uint32_t>(); n > 0; n--) {
        const auto server = reply.Get<std::uint32_t>(), number = reply.Get<std::uint32_t>();
        text += " " + std::to_string(server) + ":" + std::to_string(number);
    }
    return text;
}
/** In a process of its own, since it changes the environment; it goes on living as a session. */
One start_told(Devices devices) {
    int answer[2];
    if (pipe(answer) != 0) abort();
    const pid_t pid = fork();
    if (pid == 0) {
        std::string text = told(devices);  // which sets the variable
        text += std::string(" [") + getenv("CUDA_VISIBLE_DEVICES") + "]";
        if (write(answer[1], text.data(), text.size()) < 0) _exit(1);
        close(answer[1]);
        for (;;) pause();
    }
    close(answer[1]);
    std::string text;
    char c;
    while (read(answer[0], &c, 1) == 1) text += c;
    close(answer[0]);
    return {pid, text};
}
std::string refusal_remote(const std::string &remote) {
    try {
        Devices devices(json::parse(R"({"expose": "each", "remote": )" + remote + "}"), kEndpoint);
    } catch (const std::string &e) {
        return e;
    }
    return "";
}
}  // namespace

int main() {
    alarm(60);
    setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7", 1);
    {
        const One one = start(Devices());
        check(one.gpu == "4,5,6,7", "without a configuration, the session sees what the server sees");
        end(one);
    }
    {
        const One one = start(make(R"({"expose": "each", "gpus": [2, 0]})", Devices::NewBoard()));
        check(one.gpu == "6,4", "each: the GPUs asked, in that order, among those allowed to the server");
        end(one);
    }
    {
        const Devices bond = make(R"({"expose": "bond"})", Devices::NewBoard());
        std::vector<One> sessions;
        std::map<std::string, int> uses;
        for (int i = 0; i < 8; i++) sessions.push_back(start(bond)), uses[sessions.back().gpu]++;
        check(uses.size() == 4 && uses["4"] == 2 && uses["5"] == 2 && uses["6"] == 2 && uses["7"] == 2,
              "bond: eight sessions on four GPUs are two for each");
        const std::string freed = sessions[5].gpu;
        end(sessions[5]);
        sessions[5] = start(bond);
        check(sessions[5].gpu == freed, "bond: the place of a session that was killed is given again");
        for (const One &one : sessions) end(one);
    }
    {
        const Devices bond = make(R"({"expose": "bond", "gpus": [0, 1, 2]})", Devices::NewBoard());
        std::string order;
        for (int i = 0; i < 6; i++) {
            const One one = start(bond);
            order += one.gpu;
            end(one);
        }
        check(order == "456456", "bond: one session after the other, the GPUs take turns");
    }
    {
        const int board = Devices::NewBoard();
        const Devices first = make(R"({"expose": "bond", "gpus": [0, 1]})", board);
        const Devices second = make(R"({"expose": "bond", "gpus": [1, 2]})", board);
        const One a = start(first), b = start(first), c = start(second);
        check(a.gpu == "4" && b.gpu == "5" && c.gpu == "6", "bond: two endpoints of a server know of each other");
        end(a), end(b), end(c);
    }
    {
        // All at the same time: none may see the count that another is about to change.
        Devices bond = make(R"({"expose": "bond", "gpus": [0, 1, 2, 3]})", Devices::NewBoard());
        int answer[2];
        if (pipe(answer) != 0) return 1;
        std::vector<pid_t> all;
        for (int i = 0; i < 64; i++) {
            const pid_t pid = fork();
            if (pid == 0) {
                bond.Expose();
                if (write(answer[1], getenv("CUDA_VISIBLE_DEVICES"), 1) != 1) _exit(1);
                for (;;) pause();
            }
            all.push_back(pid);
        }
        std::map<char, int> uses;
        for (int i = 0; i < 64; i++) {
            char gpu;
            if (read(answer[0], &gpu, 1) == 1) uses[gpu]++;
        }
        for (const pid_t pid : all) kill(pid, SIGKILL), waitpid(pid, nullptr, 0);
        check(uses['4'] == 16 && uses['5'] == 16 && uses['6'] == 16 && uses['7'] == 16,
              "bond: 64 sessions together, 16 for each GPU");
    }
    check(!refusal(R"({"expose": "bond", "gpus": [4]})").empty(), "refused: a GPU that the server was not given");
    check(!refusal(R"({"expose": "bond", "gpus": ["GPU-1234"]})").empty(),
          "refused: a UUID that the server was not given");
    check(!refusal(R"({"expose": "bond", "gpus": [1, 1]})").empty(), "refused: the same GPU twice");
    check(!refusal(R"({"expose": "bond", "gpus": []})").empty(), "refused: an empty list");
    check(!refusal(R"({"expose": "bond", "gpus": ["0,1"]})").empty(), "refused: two GPUs in one name");
    check(!refusal(R"({"expose": "bond", "gpus": [-1]})").empty(), "refused: a negative index");
    check(!refusal(R"({"expose": "all"})").empty(), "refused: an unknown way");
    check(!refusal(R"({"gpus": [0]})").empty(), "refused: no way");
    check(!refusal(R"({"expose": "bond", "gpu": [0]})").empty(), "refused: an unknown key");
    check(!refusal(R"("bond")").empty(), "refused: not an object");

    // GPUs of other servers
    {
        const One one = start_told(make(R"({"expose": "each", "gpus": [0, 1]})", Devices::NewBoard()));
        check(one.gpu == "| [4,5]", "without other servers, the client is told nothing");
        end(one);
    }
    const char *kBoth = R"({"expose": "%s", "gpus": [0, 1], "remote": [
        {"server_address": "127.0.0.1", "port": "1111", "gpus": 2},
        {"server_address": "127.0.0.1", "port": 2222, "suite": "infiniband-rdma", "protocol": "ib", "gpus": [3]}]})";
    char each[512], bonded[512];
    snprintf(each, sizeof(each), kBoth, "each");
    snprintf(bonded, sizeof(bonded), kBoth, "bond");
    {
        const One one = start_told(with_remote(each, Devices::NewBoard()));
        check(one.gpu == "1111 2222 | 0:0 0:1 1:0 1:1 2:3 [4,5]",
              "each: first the GPUs of this machine, then the others");
        end(one);
    }
    {
        const Devices bond = with_remote(bonded, Devices::NewBoard());
        std::map<std::string, int> uses;
        std::vector<One> sessions;
        for (int i = 0; i < 10; i++) sessions.push_back(start_told(bond)), uses[sessions.back().gpu]++;
        check(uses["| [4]"] == 2 && uses["| [5]"] == 2 && uses["1111 2222 | 1:0 []"] == 2 &&
                  uses["1111 2222 | 1:1 []"] == 2 && uses["1111 2222 | 2:3 []"] == 2,
              "bond: ten sessions on five GPUs of three servers are two for each");
        for (const One &one : sessions) end(one);
    }
    {
        const One one = start_told(with_remote(R"({"expose": "each", "gpus": [], "remote": [
            {"server_address": "127.0.0.1", "port": "1111", "gpus": 2}]})", Devices::NewBoard()));
        check(one.gpu.rfind("1111 | 1:0 1:1", 0) == 0, "a server without GPUs of its own");
        end(one);
    }
    check(refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "gpus": 1}])").empty(), "a remote server");
    check(!refusal_remote("[]").empty(), "refused: no server");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "gpus": 1}])").empty(), "refused: no port");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111"}])").empty(),
          "refused: unknown number of GPUs");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "gpus": 0}])").empty(),
          "refused: zero GPUs");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "gpus": [1, 1]}])").empty(),
          "refused: a GPU twice");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "gpus": 1, "x": 1}])").empty(),
          "refused: an unknown key");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "suite": "x", "gpus": 1}])").empty(),
          "refused: an unknown suite");
    check(!refusal_remote(R"([{"server_address": "127.0.0.1", "port": "1111", "gpus": 1},)"
                          R"( {"server_address": "127.0.0.1", "port": "1111", "gpus": 1}])")
               .empty(),
          "refused: a server twice");
    setenv("CUDA_VISIBLE_DEVICES", "", 1);
    check(!refusal(R"({"expose": "bond"})").empty(), "refused: no GPU at all");
    return failures == 0 ? 0 : 1;
}
