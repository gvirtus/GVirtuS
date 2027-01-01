#include <gvirtus/common/ClientFunctions.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>

namespace gvirtus::common::client_functions {
namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kMostMessages = 1024;

std::mutex mutex;
std::condition_variable ready, done;
std::deque<Event> events;
std::map<std::uint64_t, std::string> messages;
struct Waiting {  // where the answer goes, if somebody waits
    std::int64_t *answer;
    std::string *reply;
};
std::map<std::uint64_t, Waiting> pending;
std::uint64_t next_sequence = 1;
Clock::time_point last_request = Clock::now();
bool serving = false;  // the client is executing a function

std::uint64_t submit(void *function, std::int64_t level, std::string message, Waiting waiting) {
    const std::uint64_t sequence = next_sequence++;
    pending[sequence] = waiting;
    events.push_back({reinterpret_cast<std::uint64_t>(function), sequence, message.size(), level});
    if (!message.empty()) messages[sequence] = std::move(message);
    ready.notify_all();
    return sequence;
}
}  // namespace

bool &Answering() {
    static thread_local bool answering = false;
    return answering;
}

std::int64_t Run(void *function, std::int64_t level, std::string message, std::string *reply) {
    if (Answering()) {
        Tell(function, level, std::move(message));
        return kNoAnswer;
    }
    std::unique_lock<std::mutex> lock(mutex);
    std::int64_t answer = kNoAnswer;
    const std::uint64_t sequence = submit(function, level, std::move(message), {&answer, reply});
    // A client that went away must not leave the device blocked for ever.
    while (pending.count(sequence) != 0) {
        done.wait_for(lock, std::chrono::seconds(1));
        if (!serving && pending.count(sequence) != 0 && Clock::now() - last_request > std::chrono::seconds(10)) {
            pending[sequence] = {};
            break;
        }
    }
    return answer;
}

void Tell(void *function, std::int64_t level, std::string message) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!message.empty() && messages.size() >= kMostMessages) return;  // the client does not read them
    submit(function, level, std::move(message), {});
}

void Next(Event &event) {
    std::unique_lock<std::mutex> lock(mutex);
    serving = false;
    const auto previous = pending.find(event.sequence);
    if (previous != pending.end()) {
        if (previous->second.answer != nullptr) *previous->second.answer = event.level;
        pending.erase(previous);
        done.notify_all();
    }
    event = {};
    last_request = Clock::now();
    // Returning now and then lets the session notice a closed connection.
    if (ready.wait_for(lock, std::chrono::milliseconds(200), [] { return !events.empty(); })) {
        event = events.front();
        events.pop_front();
        serving = true;
    }
    last_request = Clock::now();
}

bool Message(std::uint64_t sequence, std::string &message) {
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = messages.find(sequence);
    if (it == messages.end()) return false;
    message = std::move(it->second);
    messages.erase(it);
    return true;
}

bool Reply(std::uint64_t sequence, std::string content) {
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = pending.find(sequence);
    if (it == pending.end() || it->second.reply == nullptr) return false;
    *it->second.reply = std::move(content);
    return true;
}
}  // namespace gvirtus::common::client_functions
