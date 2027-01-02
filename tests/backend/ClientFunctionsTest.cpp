/** Functions that the server asks the client to run, and what it says about a node that changed. */
#include <gvirtus/common/ClientFunctions.h>

#include <atomic>
#include <cassert>
#include <thread>

#include "gvirtus_recapture.h"

using namespace gvirtus::common::client_functions;
namespace recapture = gvirtus::recapture;

namespace {
int a, b;  // their addresses stand for functions

Event Following(Event previous) {
    for (int i = 0; i < 100; i++) {
        Next(previous);
        if (previous.function != 0) return previous;
    }
    assert(false && "nothing arrived");
    return {};
}

void AnswersReachWhoAsked() {
    std::atomic<std::int64_t> answer{0};
    std::thread server([&] { answer = Run(&a, 3, "question"); });
    Event event = Following({});
    assert(event.function == reinterpret_cast<std::uint64_t>(&a) && event.level == 3 && event.length == 8);
    std::string message;
    assert(Message(event.sequence, message) && message == "question");
    assert(!Message(event.sequence, message));  // only once
    assert(answer == 0);                        // it still waits
    event.level = 42;
    Next(event);
    server.join();
    assert(answer == 42);
}

void TellingDoesNotWait() {
    Tell(&a);
    Tell(&b, 5);
    Event event = Following({});
    assert(event.function == reinterpret_cast<std::uint64_t>(&a) && event.length == 0);
    event = Following(event);
    assert(event.function == reinterpret_cast<std::uint64_t>(&b) && event.level == 5);
    Next(event);
    assert(event.function == 0);
}

struct Params {
    std::int64_t type;
    double value;
};
void MessagesAreCheckedBeforeUse() {
    std::string message(sizeof(recapture::Header), '\0');
    const Params before{1, 2.5}, after{7, -1};
    recapture::append(message, 0, &before, "abc", 3);
    recapture::append(message, 1, &after, nullptr, 0);
    recapture::Header header;
    memcpy(&header, message.data(), sizeof(header));

    Params read{};
    std::vector<std::uint64_t> content;
    const char *next = message.data() + sizeof(header), *end = message.data() + message.size();
    assert(recapture::extract(header, 0, next, end, read, content) && read.value == 2.5);
    assert(memcmp(content.data(), "abc", 3) == 0);
    assert(recapture::extract(header, 1, next, end, read, content) && read.type == 7 && next == end);

    next = message.data() + sizeof(header);
    assert(!recapture::extract(header, 0, next, next + sizeof(Params) + 2, read, content));  // cut
    header.size[0] = recapture::kAbsent - 1;
    assert(!recapture::extract(header, 0, next, end, read, content));
    recapture::append<Params>(message, 0, nullptr, nullptr, 0);
    memcpy(&header, message.data(), sizeof(header));
    next = message.data() + sizeof(header);
    end = message.data() + message.size();
    assert(!recapture::extract(header, 0, next, end, read, content));
}
}  // namespace

int main() {
    AnswersReachWhoAsked();
    TellingDoesNotWait();
    MessagesAreCheckedBeforeUse();
}
