#pragma once

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#include <string>

#include <sys/stat.h>

namespace gvirtus::common {
/**
 * JSON class.
 * This class is a wrapper of nlohmann::json class.
 * When you are starting this class you must indicate a type of class, here
 * called T. This serves to parser method to determine how to construct an
 * object from a json file or as a json file to build from a given class.
 * @tparam T: T must be a class. This class must have the functions to_json and
 * from_json defined. See Property.h for more info
 */
template<typename T>
class JSON {
 public:
  /**
   * Default constructor
   */
  JSON() = default;

  /**
   * Parameterized constructor
   * @param file_path: the path where json file is located
   */
  explicit JSON(const std::string &file_path) { path(file_path); }
  /**
   * This method loads the contents of the json file into the json object using
   * a std::fstream file handler.
   * The path is a string, and not std::filesystem::path: this header is part of the client, which is loaded in programs
   * made by any compiler. The layout of that class changed with GCC 9, and a program that exports its functions, as
   * those linked with -rdynamic, would replace ours with its own.
   * @param file_path: the path where json file is located
   * @return reference to itself (Fluent Interface API)
   */
  JSON &path(const std::string &file_path) {
    static const std::string kExtension = ".json";
    struct stat status;
    if (file_path.size() <= kExtension.size() ||
        file_path.compare(file_path.size() - kExtension.size(), kExtension.size(), kExtension) != 0 ||
        stat(file_path.c_str(), &status) != 0 || !S_ISREG(status.st_mode))
      throw std::ifstream::failure("No such file, or file is irregular");
    _handler.exceptions(std::ios::failbit | std::ios::badbit);
    _handler.open(file_path);
    _file_path = file_path;
    _handler >> _json;
    return *this;
  }

/**
 * @return the path where json file is located
 */
  const std::string &path() const { return _file_path; }
/**
 * @return copy of the object built from json file
 */
  T parser() {
    if (!_json.is_null()) {
      auto object = _json.get<T>();
      return object;
    }

    return T();
  }

/**
 *  Class destroyer
 */
  ~JSON() {
    _json.clear();
    _handler.close();
    _file_path.clear();
  }

 private:
  nlohmann::json _json;
  std::ifstream _handler;
  std::string _file_path;
};  // namespace gvirtus::util
}
