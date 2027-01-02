/** What the server does with clients that are slow, strange, or lose a connection. No GPU and no plugin is needed. */
#include "Session.h"
#include "TcpCommunicator.h"

#include <gvirtus/backend/Streaming.h>
#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/Buffer.h>

#include <netinet/in.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>

namespace common = gvirtus::common;
using gvirtus::backend::Session;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::TcpCommunicator;
using Clock = std::chrono::steady_clock;

std::string getEnvVar(std::string const &) { return ""; }

namespace {
std::atomic<int> failures{0};
std::uint16_t port = 0;
int server_log = -1;  // a file in memory
void check(bool condition, const char *what) {
    printf("%s  %s\n", condition ? "ok    " : "FAILED", what);
    fflush(stdout);
    if (!condition) failures++;
}
double since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

/** Two routines that end the session that runs them. */
int bad_access(gvirtus::backend::Streaming &) {
    *reinterpret_cast<volatile int *>(0x1230) = 1;
    return 0;
}
int bad_exception(gvirtus::backend::Streaming &) { throw "nobody catches this"; }

[[noreturn]] void serve(TcpCommunicator &listener) {
    signal(SIGCHLD, SIG_IGN);
    gvirtus::backend::Streaming::Routines()["badAccess"] = bad_access;
    gvirtus::backend::Streaming::Routines()["badException"] = bad_exception;
    for (;;) {
        auto *client = const_cast<Communicator *>(listener.Accept());
        if (fork() == 0) {
            listener.StopListening();
            Session::HandlerList none;
            gvirtus::communicators::Security security;
            Session session(none, listener, getppid(), security, log4cplus::Logger::getInstance(LOG4CPLUS_TEXT("test")));
            session.Run(std::unique_ptr<Communicator>(client));
            _exit(0);
        }
        client->StopListening();
        delete client;
    }
}

std::string request(const char *routine, const std::string &payload, std::uint64_t after = 0, std::uint64_t order = 0) {
    common::RequestHeader header{};
    header.magic = common::RequestHeader::kMagic;
    header.nameLength = static_cast<std::uint16_t>(strlen(routine));
    header.flags = order > 0 ? common::RequestHeader::kOneWay : 0;
    header.payload = payload.size();
    header.after = after;
    header.order = order;
    header.Seal();
    return std::string(reinterpret_cast<const char *>(&header), sizeof(header)) + routine + payload;
}
std::string join_request(const std::string &id) {
    Buffer b;
    b.AddString(id.c_str());
    b.Add<std::uint32_t>(common::kSessionVersion);
    return request(common::kSessionRoutine, std::string(b.GetBuffer(), b.GetBufferSize()));
}

class Client {
 public:
    Client() : mFd(socket(AF_INET, SOCK_STREAM, 0)) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(mFd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) abort();
    }
    explicit Client(const std::string &id) : Client() {
        Send(join_request(id));
        common::ReplyHeader header;
        common::SessionReply reply{};
        if (Receive(&header, sizeof(header)) && Receive(&reply, sizeof(reply))) fresh = static_cast<int>(reply.fresh);
    }
    ~Client() { close(mFd); }
    bool Send(const std::string &text) { return send(mFd, text.data(), text.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(text.size()); }
    bool Receive(void *data, size_t size, int seconds = 5) {
        const timeval limit{seconds, 0};
        setsockopt(mFd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        return recv(mFd, data, size, MSG_WAITALL) == static_cast<ssize_t>(size);
    }
    bool Answered(int seconds = 5) {
        common::ReplyHeader header;
        return Receive(&header, sizeof(header), seconds) && header.Valid();
    }
    /** The server has closed the connection, rather than being silent. */
    bool Dropped(int seconds = 5) {
        const timeval limit{seconds, 0};
        setsockopt(mFd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        char byte;
        const ssize_t count = recv(mFd, &byte, 1, 0);
        return count == 0 || (count < 0 && errno == ECONNRESET);
    }
    int fresh = -1;

 private:
    int mFd;
};

void joining() {
    {
        Client a("aa01"), b("aa01"), other("aa02");
        check(a.fresh == 1 && b.fresh == 0 && other.fresh == 1, "the reply tells who starts a session and who joins it");
    }
    sleep_ms(500);
    check(Client("aa01").fresh == 1, "a session that has ended is not taken for the same");
}

void order() {
    Client a("bb01"), b("bb01");
    b.Send(request("unknown", "", 1));
    sleep_ms(300);
    a.Send(request("unknown", "", 0, 1));
    check(b.Answered(), "a request waits for the one before it, on another connection");
}

void lost_connection() {
    Client b("cc01");
    {
        Client a("cc01");
        a.Send(request("unknown", std::string(100, 'x'), 0, 1).substr(0, 90));  // interrupted
    }
    b.Send(request("unknown", "", 1));
    check(b.Dropped(), "a connection lost during a request: those that follow fail");
}

void lost_request() {
    Client a("dd01"), b("dd01");
    b.Send(request("unknown", "", 1));  // the first one never left the client
    sleep_ms(200);
    Client c("dd01");
    c.Send(request(common::kLostRoutine, ""));
    check(b.Dropped(), "a request that the client reports as lost: those that follow fail");
}

void orderly_end() {
    Client b("ee01");
    {
        Client a("ee01");
        a.Send(request("unknown", "", 0, 1));
    }
    sleep_ms(200);
    b.Send(request("unknown", "", 1));
    check(b.Answered(), "a thread that ends breaks nothing");
}

void malformed() {
    std::string text = join_request("ff01");
    check((Client().Send("GET / HTTP/1.1\r\n\r\n"), true), "strangers");
    for (const std::string &id : {std::string(), std::string("no/slash"), std::string(900, 'a'), std::string("ff\n01")}) {
        Client c;
        c.Send(join_request(id));
        check(c.Dropped(), "a session with a bad name is refused");
    }
    Buffer b;
    const std::string endless(64, 'a');
    b.Add<size_t>(endless.size());
    b.Add(endless.data(), endless.size());
    Client c;
    c.Send(request(common::kSessionRoutine, std::string(b.GetBuffer(), b.GetBufferSize())));
    check(c.Dropped(), "a name without an end is refused");
    Client d;
    d.Send(request("unknown", ""));
    check(d.Dropped(), "a request before the session is refused");
    Client e;
    e.Send(request(common::kSessionRoutine, std::string(2000, 'x')));
    check(e.Dropped(), "a large session request is refused");
}

void silent_on_the_session_socket() {
    Client a("ab01");
    std::ifstream list("/proc/net/unix");
    std::string line, name;
    while (std::getline(list, line))
        if (line.find("@gvirtus/") != std::string::npos && line.find("/ab01") != std::string::npos)
            name = line.substr(line.find('@') + 1);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path + 1, name.data(), name.size());
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    const bool connected = connect(fd, reinterpret_cast<sockaddr *>(&address),
                                   static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size())) == 0;
    const auto start = Clock::now();
    Client b("ab01");
    check(connected && b.fresh == 0 && since(start) < 3, "a silent process on the socket of a session does not block it");
    close(fd);
}

void crash() {
    Client a("ad01"), b("ad01"), other("ad02");
    b.Send(request("badAccess", ""));
    check(a.Dropped() && b.Dropped(), "a crash ends the session");
    other.Send(request("unknown", ""));
    check(other.Answered(), "a crash does not touch the other sessions");
    Client c("ad03");
    c.Send(request("badException", ""));
    check(c.Dropped(), "an exception that nobody catches ends the session");
    std::string log(1 << 20, '\0');
    log.resize(std::max<ssize_t>(0, pread(server_log, &log[0], log.size(), 0)));
    check(log.find("session crashed in badAccess: SIGSEGV at address 0x1230, code 1, process ") != std::string::npos,
          "the report of a crash says what happened, and where");
    check(log.find("uncaught exception in badException: nobody catches this\n") != std::string::npos &&
              log.find("session crashed in badException: SIGABRT, process ") != std::string::npos,
          "the report of a crash tells the exception");
    if (failures > 0) printf("%s\n", log.c_str());
}

void slow() {
    Client c;
    const std::string text = join_request("ac01");
    const auto start = Clock::now();
    size_t sent = 0;
    while (since(start) < 25 && sent < text.size() && !c.Dropped(1)) c.Send(text.substr(sent++, 1));
    const double seconds = since(start);
    printf("        %.1f s\n", seconds);
    check(seconds > 13 && seconds < 18, "who sends one byte a second is dropped like who is silent");
}
}  // namespace

int main() {
    TcpCommunicator listener("tcp://127.0.0.1:0");
    listener.Serve();
    sockaddr_in address{};
    socklen_t size = sizeof(address);
    getsockname(listener.NativeHandle(), reinterpret_cast<sockaddr *>(&address), &size);
    port = ntohs(address.sin_port);
    server_log = memfd_create("server-log", MFD_CLOEXEC);
    const pid_t server = fork();
    if (server == 0) {
        dup2(server_log, STDERR_FILENO);
        serve(listener);
    }
    listener.StopListening();
    std::thread other(slow);
    for (const auto test : {joining, order, lost_connection, lost_request, orderly_end, malformed,
                            silent_on_the_session_socket, crash})
        test();
    other.join();
    kill(server, SIGKILL);
    return failures == 0 ? 0 : 1;
}
