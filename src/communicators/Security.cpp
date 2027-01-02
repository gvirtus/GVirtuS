#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/communicators/Security.h>

#include <dlfcn.h>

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
struct Implementation {
    gvirtus::communicators::protect_t *protect;
    gvirtus::communicators::check_key_t *check_key;
};
const Implementation &implementation() {
    static const Implementation functions = []() -> Implementation {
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
        const Implementation found{
            reinterpret_cast<gvirtus::communicators::protect_t *>(dlsym(library, "gvirtus_protect")),
            reinterpret_cast<gvirtus::communicators::check_key_t *>(dlsym(library, "gvirtus_check_key"))};
        if (found.protect == nullptr || found.check_key == nullptr) throw "Security: " + path + " is not valid.";
        return found;
    }();
    return functions;
}
}  // namespace

void Security::Check() const {
    if (enabled()) implementation().check_key(keyFile);
}

std::shared_ptr<Communicator> Security::Protect(std::shared_ptr<Communicator> connection, bool server,
                                                const std::string &session) const {
    if (!enabled()) return connection;
    connection->SetPatience(15);  // for the whole handshake: a stranger must not hold resources
    std::shared_ptr<Communicator> result(
        implementation().protect(connection, mode == Mode::Encrypt, server, keyFile, session));
    connection->SetPatience(0);
    return result;
}
