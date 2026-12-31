/** Options to compile device code: server side of gvirtus_images.h. */
#pragma once
#include <gvirtus/backend/Arguments.h>

#include <vector>

namespace gvirtus::images {
enum { kInfo = 3, kError = 5 };

/** Options with the log buffers of the caller replaced by the ones of the reply. */
template <class Option>
struct Options {
    unsigned count;
    Option *options;
    void **values;
    char *info, *error;
    std::vector<void *> actual;

    explicit Options(backend::Arguments &a) {
        count = a.Value<unsigned>();
        options = a.Pointer<Option *>();
        values = a.Pointer<void **>();
        info = a.Pointer<char *>();
        error = a.Pointer<char *>();
        for (unsigned i = 0; i < count; i++)
            actual.push_back(static_cast<int>(options[i]) == kInfo    ? info
                             : static_cast<int>(options[i]) == kError ? error
                                                                     : values[i]);
    }
    void Return() {  // sizes and times come back in the values
        for (unsigned i = 0; i < count; i++)
            if (static_cast<int>(options[i]) != kInfo && static_cast<int>(options[i]) != kError) values[i] = actual[i];
    }
};
}  // namespace gvirtus::images
