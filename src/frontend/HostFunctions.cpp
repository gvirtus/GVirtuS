#include <gvirtus/common/ClientFunctions.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Call.h>
#include <gvirtus/frontend/HostFunctions.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

using gvirtus::common::client_functions::Event;
using gvirtus::frontend::Call;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;

namespace gvirtus::frontend::host_functions {
namespace {
constexpr ErrorCodes kErrors{801, 999, 999};

std::mutex mutex;
std::function<void(const std::function<void()> &)> surroundings;

thread_local std::uint64_t current = 0;  // the question that is being answered

void serve() {
    Frontend::Unordered() = true;
    Event event{};
    for (;;) {
        Call call("gvirtusNextCallback");
        call.InOut(&event, sizeof(event));
        call.Invoke();
        if (call.Status(kErrors) != 0) return;
        if (event.function == 0) continue;
        const auto *f = reinterpret_cast<const HostFunction *>(event.function);
        std::string message(event.length, '\0');
        if (event.length > 0) {
            Call text("gvirtusLogMessage");
            text.Value<std::uint64_t>(event.sequence);
            text.Out(&message[0], message.size());
            text.Invoke();
            text.Status(kErrors);
        }
        if (f->question != nullptr) {
            current = event.sequence;
            event.level = f->question(f->data, static_cast<int>(event.level), message.data(), message.size());
            continue;
        }
        const auto run = [&] {
            if (f->listener != nullptr)
                f->listener(f->data, static_cast<int>(event.level), &message[0], message.size());
            else
                f->function(f->data);
        };
        std::function<void(const std::function<void()> &)> around;
        {
            std::lock_guard<std::mutex> lock(mutex);
            around = surroundings;
        }
        if (around)
            around(run);
        else
            run();
        ManagedMemory::ReleaseToDevice();
    }
}

std::atomic<bool> in_use{false};
void *publish(const HostFunction &function) {
    static std::once_flag once;
    std::call_once(once, [] {
        in_use = true;
        std::thread(serve).detach();
    });
    return new HostFunction(function);
}
}  // namespace

void *Publish(Function function, void *data) { return publish({function, data, nullptr, nullptr}); }
void *Publish(Listener listener, void *data) { return publish({nullptr, data, listener, nullptr}); }
void *Publish(Question question, void *data) { return publish({nullptr, data, nullptr, question}); }

bool InUse() { return in_use; }

void Reply(const void *content, size_t size) {
    Call call("gvirtusHostAnswer");
    call.Value<std::uint64_t>(current);
    call.In(content, size);
    call.Invoke();
}

void SetSurroundings(std::function<void(const std::function<void()> &run)> around) {
    std::lock_guard<std::mutex> lock(mutex);
    surroundings = std::move(around);
}
}  // namespace gvirtus::frontend::host_functions
