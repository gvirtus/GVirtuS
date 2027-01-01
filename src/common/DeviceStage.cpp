#include <gvirtus/common/DeviceStage.h>

gvirtus::common::device_stage::Provider &gvirtus::common::device_stage::Functions() {
    static Provider provider;
    return provider;
}
