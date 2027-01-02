/** Peers without the key, altered data and mismatched settings must be refused. */
#include "TcpCommunicator.h"

#include <gvirtus/communicators/Security.h>

#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

using gvirtus::communicators::Communicator;
using gvirtus::communicators::TcpCommunicator;

extern "C" Communicator *gvirtus_protect(std::shared_ptr<Communicator>, bool, bool, const std::string &,
                                         const std::string &);

namespace {
int failures = 0;
void check(bool condition, const char *what) {
    printf("%s  %s\n", condition ? "ok    " : "FAILED", what);
    if (!condition) failures++;
}

using Side = std::function<void(int)>;
void pair(const Side &server, const Side &client) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) abort();
    std::thread thread([&] { server(fds[0]); });
    client(fds[1]);
    thread.join();
}

std::shared_ptr<Communicator> plain(int fd) {
    auto c = std::make_shared<TcpCommunicator>(fd, "test");
    c->SetBuffered(true);
    return c;
}
std::unique_ptr<Communicator> secure(int fd, bool encrypt, bool server, const std::string &key, const char *session) {
    return std::unique_ptr<Communicator>(gvirtus_protect(plain(fd), encrypt, server, key, session));
}

std::string key_file(const char *name, const std::string &content, int mode = 0600) {
    const std::string path = std::string(name) + "." + std::to_string(getpid());
    std::ofstream(path) << content << "\n";
    chmod(path.c_str(), mode);
    return path;
}

/** Echoes one block; true if both sides agree on its content. */
bool exchange(bool encrypt, const std::string &server_key, const std::string &client_key, const char *server_session,
              const char *client_session, size_t size) {
    bool served = false, received = false;
    pair(
        [&](int fd) {
            try {
                auto c = secure(fd, encrypt, true, server_key, server_session);
                std::vector<char> data(size);
                c->ReadExact(data.data(), size);
                c->Write(data.data(), size);
                c->Sync();
                served = true;
            } catch (const std::string &) {
            }
        },
        [&](int fd) {
            try {
                auto c = secure(fd, encrypt, false, client_key, client_session);
                std::vector<char> data(size), echo(size);
                for (size_t i = 0; i < size; i++) data[i] = static_cast<char>(i * 31 + (i >> 12));
                std::thread writer;
                c->Write(data.data(), size);
                c->Sync();
                c->ReadExact(echo.data(), size);
                received = echo == data;
            } catch (const std::string &) {
            }
        });
    return served && received;
}
}  // namespace

int main() {
    signal(SIGPIPE, SIG_IGN);
    const std::string good = key_file("good", "5f0c3a7be1d24c6f8a9b0c1d2e3f40515f0c3a7be1d24c6f8a9b0c1d2e3f4051");
    const std::string other = key_file("other", "0000000000000000000000000000000000000000000000000000000000000001");
    const std::string weak = key_file("weak", "secret");
    const std::string open = key_file("open", "5f0c3a7be1d24c6f8a9b0c1d2e3f4051", 0644);

    for (const bool encrypt : {false, true}) {
        printf("%s\n", encrypt ? "encrypt" : "authenticate");
        for (const size_t size : {1u, 16384u, 16385u, 5000000u})
            check(exchange(encrypt, good, good, "s", "s", size), "same key: data is delivered");
        check(!exchange(encrypt, good, other, "s", "s", 1), "different key: refused");
        check(!exchange(encrypt, good, good, "s", "t", 1), "different session: refused");
        check(!exchange(encrypt, good, weak, "s", "s", 1), "short key: refused");
        check(!exchange(encrypt, good, open, "s", "s", 1), "key readable by others: refused");
        check(!exchange(encrypt, good, "missing", "s", "s", 1), "missing key: refused");
    }

    // The time is for the whole handshake: one byte now and then does not extend it.
    bool late = false;
    double waited = 0;
    pair(
        [&](int fd) {
            const auto start = std::chrono::steady_clock::now();
            auto c = plain(fd);
            c->SetPatience(1);
            try {
                std::unique_ptr<Communicator>(gvirtus_protect(c, true, true, good, "s"));
            } catch (const std::string &) {
                late = true;
            }
            waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        },
        [&](int fd) {
            const char record[] = {22, 3, 1, 2, 0, 1, 0, 1, (char)252, 3, 3};
            for (int i = 0; i < 11; i++) {
                if (write(fd, record + i, 1) != 1) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
            close(fd);
        });
    check(late && waited < 2, "slow handshake: dropped in time");

    bool refused = false;
    pair(
        [&](int fd) {
            try {
                secure(fd, true, true, good, "s");
            } catch (const std::string &) {
                refused = true;
            }
        },
        [&](int fd) {
            auto c = plain(fd);
            const std::string request(200, 'x');
            c->Write(request.data(), request.size());
            c->Sync();
            c->Close();
        });
    check(refused, "client without protection: refused");

    // An intermediary that relays everything and flips one bit after the handshake.
    bool altered = false, leaked = false;
    int left[2], right[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, left) != 0 || socketpair(AF_UNIX, SOCK_STREAM, 0, right) != 0) abort();
    const std::string secret = "the content of this request must not be visible on the wire";
    std::thread server([&] {
        try {
            auto c = secure(right[1], true, true, good, "s");
            std::string data(secret.size(), '\0');
            c->ReadExact(&data[0], data.size());
        } catch (const std::string &) {
            altered = true;
        }
    });
    std::thread back([&] {
        char data[4096];
        for (ssize_t n; (n = read(right[0], data, sizeof(data))) > 0;)
            if (write(left[1], data, n) != n) break;
        shutdown(left[1], SHUT_WR);
    });
    std::thread forth([&] {
        char data[65536];
        for (ssize_t n; (n = read(left[1], data, sizeof(data))) > 0;) {
            const std::string text(data, n);
            if (text.find("content of this") != std::string::npos) leaked = true;
            if (n == static_cast<ssize_t>(secret.size()) + 22) data[n / 2] ^= 1;  // header, type and tag
            if (write(right[0], data, n) != n) break;
        }
        shutdown(right[0], SHUT_WR);
    });
    try {
        auto c = secure(left[0], true, false, good, "s");
        c->Write(secret.data(), secret.size());
        c->Sync();
        char byte;
        c->Read(&byte, 1);
    } catch (const std::string &) {
    }
    server.join();
    close(right[0]), close(left[1]);
    forth.join();
    back.join();
    check(altered, "altered request: refused");
    check(!leaked, "encrypted request: not readable on the wire");

    for (const bool encrypt : {false, true}) {
        const size_t size = 256 << 20;
        double seconds = 0;
        pair(
            [&](int fd) {
                auto c = secure(fd, encrypt, true, good, "s");
                std::vector<char> data(size, 1);
                c->Write(data.data(), size);
                c->Sync();
                char byte;
                c->Read(&byte, 1);
            },
            [&](int fd) {
                auto c = secure(fd, encrypt, false, good, "s");
                std::vector<char> data(size, 2);
                const auto start = std::chrono::steady_clock::now();
                c->ReadExact(data.data(), size);
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                c->Write("x", 1);
                c->Sync();
            });
        printf("%s: %.2f GB/s\n", encrypt ? "encrypt" : "authenticate", size / seconds / 1e9);
    }
    for (const auto &path : {good, other, weak, open}) unlink(path.c_str());
    return failures == 0 ? 0 : 1;
}
