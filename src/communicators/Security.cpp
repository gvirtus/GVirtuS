#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/communicators/Security.h>

#include <dlfcn.h>
#include <sys/socket.h>
#include <sys/time.h>

#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>

using gvirtus::communicators::Communicator;
using gvirtus::communicators::Security;

Security Security::Load(const std::string &configuration) {
    Security security;
    std::ifstream file(configuration);
    if (!file) throw "Cannot open configuration file '" + configuration + "'.";
    try {
        nlohmann::json j;
        file >> j;
        if (!j.contains("security")) return security;
        const auto &section = j.at("security");
        const std::string mode = section.at("mode");
        if (mode == "none") return security;
        if (mode == "authenticate")
            security.mode = Mode::Authenticate;
        else if (mode == "encrypt")
            security.mode = Mode::Encrypt;
        else
            throw "Security: unknown mode '" + mode + "'.";
        security.keyFile = section.at("psk_file");
    } catch (const nlohmann::json::exception &e) {
        throw "Invalid configuration file '" + configuration + "': " + e.what();
    }
    return security;
}

namespace {
void set_timeout(int fd, int seconds) {
    if (fd < 0) return;
    const timeval limit{seconds, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
}

gvirtus::communicators::protect_t *implementation() {
    static auto *function = []() -> gvirtus::communicators::protect_t * {
        const char *value = getenv("GVIRTUS_HOME");
        std::string home = value == nullptr ? "" : value;
#ifdef GVIRTUS_HOME
        if (home.empty()) home = GVIRTUS_HOME;
#endif
        const std::string path = home + "/lib/libgvirtus-communicators-secure" + gvirtus::common::kLibrarySuffix;
        // A library of its own, so that OpenSSL enters the process only when it is
        // needed and does not mix with the copy an application may bundle.
        int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
        flags |= RTLD_DEEPBIND;
#endif
        void *library = dlopen(path.c_str(), flags);
        if (library == nullptr)
            throw std::string("Security: not available in this installation (built without OpenSSL?): ") + dlerror();
        auto *symbol = reinterpret_cast<gvirtus::communicators::protect_t *>(dlsym(library, "gvirtus_protect"));
        if (symbol == nullptr) throw "Security: " + path + " is not valid.";
        return symbol;
    }();
    return function;
}
}  // namespace

std::shared_ptr<Communicator> Security::Protect(std::shared_ptr<Communicator> connection, bool server,
                                                const std::string &session) const {
    if (!enabled()) return connection;
    const int fd = connection->NativeHandle();
    set_timeout(fd, 15);  // a silent stranger must not hold resources
    std::shared_ptr<Communicator> result(
        implementation()(connection, mode == Mode::Encrypt, server, keyFile, session));
    set_timeout(fd, 0);
    return result;
}
