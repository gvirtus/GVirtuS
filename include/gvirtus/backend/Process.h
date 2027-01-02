#pragma once

#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/common/Observable.h>
#include <gvirtus/communicators/Communicator.h>
#include <gvirtus/communicators/Security.h>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include "Devices.h"
#include "Handler.h"
#include "log4cplus/configurator.h"
#include "log4cplus/logger.h"
#include "log4cplus/loggingmacros.h"

namespace gvirtus::backend {
/**
 * Process is the object used by the Backend to handle the request from a single
 * Frontend.
 */
class Process : public common::Observable {
 public:
  Process(
      std::shared_ptr<common::LD_Lib<communicators::Communicator,
                                     std::shared_ptr<communicators::Endpoint>>>
          communicator,
      std::vector<std::string> &plugins, const communicators::Security &security, const Devices &devices = Devices());
  ~Process() override;
  void Start();

 private:
  void LoadHandlers();
  void ServeDescriptors();
  void ServeByReplacement();
  [[noreturn]] void RunSession(communicators::Communicator *client, int settled);

  std::shared_ptr<common::LD_Lib<communicators::Communicator, std::shared_ptr<communicators::Endpoint>>> _communicator;
  std::vector<std::shared_ptr<common::LD_Lib<Handler>>> _handlers;

  std::vector<std::string> mPlugins;
  communicators::Security mSecurity;
  Devices mDevices;
  log4cplus::Logger logger;
};
}  // namespace gvirtus::backend
