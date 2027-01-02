/**
 * Functions of the program that the server needs to run: nodes of a graph, destructors, listeners. They wait here
 * until a thread of the client asks for the next one. The plugins share the queue, hence it is in this library.
 */
#pragma once
#include <cstdint>
#include <string>

namespace gvirtus::common::client_functions {

/** What the client receives. It sends it back, with the answer in `level`, when it asks for the next one. */
struct Event {
    std::uint64_t function;  // 0: none for now
    std::uint64_t sequence;
    std::uint64_t length;  // of the message, to be asked separately
    std::int64_t level;
};

constexpr std::int64_t kNoAnswer = INT64_MIN;

/**
 * Waits for the function to end, and returns its answer; kNoAnswer if the client went away. What the function
 * sends back, besides the number, goes to `reply`.
 */
std::int64_t Run(void *function, std::int64_t level = 0, std::string message = {}, std::string *reply = nullptr);
/** For threads that must not wait, such as those of the driver, or the one that serves the client. */
void Tell(void *function, std::int64_t level = 0, std::string message = {});

/**
 * This thread executes a request of the client's thread that runs the functions. It cannot wait for another one:
 * there Run() does as Tell(), and has no answer.
 */
bool &Answering();

/** The previous one has ended; waits a little for another. */
void Next(Event &event);
bool Message(std::uint64_t sequence, std::string &message);
/** What the function that is running sends back; false if nobody waits for it. */
bool Reply(std::uint64_t sequence, std::string content);

}  // namespace gvirtus::common::client_functions
