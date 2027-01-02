/**
 * Host memory used by graphs. A graph is a recorded computation: what it reads and writes in the memory of the
 * program is exchanged every time it runs. Here each block has a copy in the backend (a Link), updated before a
 * launch and copied back after it. The runtime and the driver share the records, as they share the graphs.
 * Graphs, executable graphs, nodes and streams are opaque handles; the error codes are the ones in common.
 */
#pragma once

#include <gvirtus/frontend/Servers.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace gvirtus::frontend::graph_memory {

/** Memory of the backend that stands for a range of this process, released with its last user. */
struct Block {
    std::uintptr_t host = 0;
    size_t size = 0;
    std::uintptr_t first = 0, last = 0;  // what has been asked for, in one piece
    char *address = nullptr;
    bool device = false;   // memory of the device: a work area, or an array that only kernels use
    bool visible = false;  // the address is known as one of the device
    int server = servers::Current();
    ~Block();
};
struct Link {
    void *host = nullptr;
    size_t size = 0;
    bool written = false;  // by the graph
    bool unsure = false;   // perhaps not: it is left alone if its content is still the same
    std::shared_ptr<Block> block;
    std::vector<char> original, content;  // of a list of addresses: as the program wrote it, and for the backend

    char *Address() const { return block->address + (reinterpret_cast<std::uintptr_t>(host) - block->host); }
    void Push() const;
    void Pull() const;
};
using Links = std::vector<std::shared_ptr<Link>>;

/**
 * The address a graph can use for memory of this process, added to `links`. The same memory has the same block: a
 * node can read what another one has written, and the driver lets a node of an executable graph change, which it
 * refuses if its memory belongs to another allocation. Does nothing if there already is an error, or no content.
 * With `kernel`, only kernels use the address: it can be the one of a mirror.
 */
void *Make(const void *pointer, size_t size, bool written, Links &links, int &error, bool kernel = false);
/** The same for a list that contains addresses: `content` is what the kernel finds there. It must not change later. */
void *MakeList(const void *list, std::vector<char> content, Links &links, int &error);

/**
 * A copy on the device of memory of this process, for an object of a library that keeps addresses. It lasts as long as
 * the objects, and the graphs, that use it; null if there is no memory. The address is known to AddressSpace.
 */
std::shared_ptr<Block> Mirror(const void *pointer, size_t size);
std::shared_ptr<Block> WorkBlock(size_t size);
/** A use of a block that a graph must not outlive; of size 0 for a work area. */
std::shared_ptr<Link> Use(const std::shared_ptr<Block> &block, const void *host, size_t size, bool written);

/** The same for a work area: memory of the device, one for all those that are at the same address of the program. */
void *MakeWork(const void *pointer, size_t size, Links &links, int &error);

/** The node of a graph now uses these. Without a graph, the one that is known to own the node. */
void Attach(const void *graph, const void *node, Links links);
/** These too, for a key that stands for more than one node. */
void AttachMore(const void *graph, const void *key, Links links);
/** The same for the instance of a node in an executable graph. */
void AttachExecutable(const void *graph, const void *node, Links links);
/** `body` belongs to a conditional node of `graph`, and runs with it. */
void Contain(const void *graph, const void *body);
/** Links of `from`, seen through the node `through` or one by one. */
void Inherit(const void *to, const void *from, const void *through = nullptr);
void Forget(const void *graph);
/** The address of the program instead of the one of its copy in the backend. */
void Unlink(const void *node, void *&address);

// Capture of streams
void CaptureBegins();
/** The nodes of a graph that is captured again are all replaced, and with them the memory they use. */
void RecaptureBegins(const void *graph);
/** Quick test: no stream is being captured by this process. */
bool NoCapture();
/** Asks whether this stream is being captured, and by which capture. */
bool Capturing(bool per_thread, const void *stream, unsigned long long &id);
/** What a captured copy uses. */
void Keep(unsigned long long id, const Links &links);
/** `active`, `id`: the answer of Capturing() before the end. `graph` is null if it failed. */
void CaptureEnds(bool active, unsigned long long id, const void *graph);

/** Launches with `submit`; a launch that involves links also waits, and copies back what the graph wrote. */
int Launch(const void *graph, const std::function<int()> &submit, const std::function<int()> &wait);

/** Names a host function for the backend: it shares the memory of the graphs that run. */
void *Publish(void (*function)(void *), void *data);

}  // namespace gvirtus::frontend::graph_memory
