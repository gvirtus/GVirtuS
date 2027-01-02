#pragma once

#include <iostream>
#include <string>
#include <vector>

#include <gvirtus/backend/Devices.h>
#include <gvirtus/common/JSON.h>

namespace gvirtus::backend {
/**
 * Property class.
 * This class is a model to represent the properties of the backend.
 */
class Property {
 public:
  /**
   * Default constructor
   */
  Property() = default;

  /**
   * This method is a setter for the class member _endpoints
   * @param endpoints: pointer to a vector of Endpoint
   * @return reference to itself (Fluent Interface API)
   */
  Property &endpoints(const int endpoints);

  /**
   * This method is a getter for the class member _endpoints
   * @return the reference to vector where Endpoint are saved
   */
  inline const int &endpoints() const { return _endpoints; }

  /**
   * This method is a setter for the class member _plugins
   * @param plugins: pointer to a vector of std::string
   * @return reference to itself (Fluent Interface API)
   */
  Property &plugins(const std::vector<std::string> &plugins);

  /**
   * This method is a getter for the class member _plugins
   * @return the reference to vector where plugins string are saved
   */
  inline std::vector<std::vector<std::string>> &plugins() { return _plugins; }

  Property &secure(bool secure);

  inline bool &secure() { return _secure; }

  /** Directories whose CUDA libraries replace those found when GVirtuS was built. */
  inline std::vector<std::string> &libraries() { return _libraries; }

  /** What the clients of each endpoint see. */
  inline std::vector<Devices> &devices() { return _devices; }

 private:
  std::vector<std::vector<std::string>> _plugins;
  int _endpoints = 0;
  bool _secure = false;
  std::vector<std::string> _libraries;
  std::vector<Devices> _devices;
};

/**
 * This function will be used by nlohmann::json object when we call
 * j.get&lt;Property&lt;(). Without this function the program doesn't know how
 * to build a property object from json object.
 * @param j: reference to json object which contains the data
 * @param p: reference to property object to be created
 */
inline void from_json(const nlohmann::json &j, Property &p) {
  int ends = 0;
  for (auto &el : j["communicator"]) {
    ends++;
    p.plugins(el["plugins"].get<std::vector<std::string>>());
    p.devices().push_back(el.contains("devices") ? Devices(el["devices"], el["endpoint"]) : Devices());
  }

  p.endpoints(ends);
  p.secure(j.value("secure_application", false));
  p.libraries() = j.value("cuda_libraries", std::vector<std::string>());
}
}  // namespace gvirtus::backend
