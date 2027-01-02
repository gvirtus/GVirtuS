#pragma once

#include <gvirtus/common/JSON.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <nlohmann/json.hpp>
#include "Endpoint.h"
#include "Endpoint_Rdma.h"
#include "Endpoint_Tcp.h"

//#define DEBUG

namespace gvirtus::communicators {
class EndpointFactory {
 public:
  /**
   * Builds the index-th endpoint of a configuration file. The index is explicit:
   * a client opens one connection per thread to the same endpoint, so an
   * implicit "next endpoint" counter would run past the end of the list.
   */
  static std::shared_ptr<Endpoint> get_endpoint(const fs::path &json_path,
                                                int endpoint_index = 0) {
    static std::mutex mutex;  // from_json() reads the shared index
    std::lock_guard<std::mutex> lock(mutex);
    ind_endpoint = endpoint_index;

    std::ifstream ifs(json_path);
    if (!ifs) throw std::string("Cannot open configuration file '") + json_path.string() + "'.";
    nlohmann::json j;
    try {
      ifs >> j;
      const std::string suite = j.at("communicator").at(endpoint_index).at("endpoint").at("suite");
      if (suite == "tcp/ip") {
        Endpoint_Tcp end;
        from_json(j, end);
        return std::make_shared<Endpoint_Tcp>(end);
      }
      if (suite == "infiniband-rdma" || suite == "ucx") {  // the same address, another library
        Endpoint_Rdma end;
        from_json(j, end);
        return std::make_shared<Endpoint_Rdma>(end);
      }
      throw std::string("EndpointFactory: unsupported suite '") + suite + "'.";
    } catch (const nlohmann::json::exception &e) {
      throw std::string("Invalid configuration file '") + json_path.string() + "': " + e.what();
    }
  }

  static int index() { return ind_endpoint; }

 private:
  static int ind_endpoint;
};
}  // namespace gvirtus::communicators
