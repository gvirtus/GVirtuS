/** Results of NPP that are addresses of constants of the library. */
#include <gvirtus/frontend/Call.h>
#include <npp.h>

using gvirtus::frontend::Call;

#define OVERRIDE(type, name, ...) extern "C" type name(__VA_ARGS__)

OVERRIDE(const NppLibraryVersion *, nppGetLibVersion, void) {
    static const NppLibraryVersion version = [] {
        NppLibraryVersion v{};
        Call call("gvirtusNppVersion");
        call.InOut(&v, sizeof(v));
        call.Invoke();
        call.Status({-9999, -2, -2});
        return v;
    }();
    return &version;
}
