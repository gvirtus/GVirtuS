#include <gvirtus/backend/Streaming.h>

using gvirtus::backend::Streaming;

std::unordered_map<std::string, Streaming::Routine> &Streaming::Routines() {
    static auto *routines = new std::unordered_map<std::string, Routine>();
    return *routines;
}
