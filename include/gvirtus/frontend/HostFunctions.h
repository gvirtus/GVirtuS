/**
 * Functions of the program that the server runs through this process: the nodes of a
 * graph, destructors, listeners of the log, questions. A thread asks the server for the next one.
 */
#pragma once
#include <cstddef>
#include <functional>

namespace gvirtus::frontend::host_functions {

using Function = void (*)(void *data);
using Listener = void (*)(void *data, int level, char *message, size_t length);

/** The server waits for the answer. The message is only valid during the call. */
using Question = int (*)(void *data, int level, const char *message, size_t length);

struct HostFunction {
    Function function;
    void *data;
    Listener listener;  // instead of the function
    Question question;  // instead of both
};

/** Within a question: content for the server, in addition to the number that is returned. */
void Reply(const void *content, size_t size);

/** What names a function for the server. It is kept for ever: the server may call it at any time. */
void *Publish(Function function, void *data);
void *Publish(Listener listener, void *data);
void *Publish(Question question, void *data);

/** False as long as the server has no function to ask for. */
bool InUse();

/** The runtime client makes the memory used by graphs coherent around each function. */
void SetSurroundings(std::function<void(const std::function<void()> &run)> around);

}  // namespace gvirtus::frontend::host_functions
