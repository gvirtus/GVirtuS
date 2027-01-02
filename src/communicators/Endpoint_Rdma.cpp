//
// Created by Mariano Aponte on 18/12/23.
//

#include "gvirtus/communicators/Endpoint_Rdma.h"
#include "gvirtus/communicators/Endpoint_Tcp.h"
#include <regex>
#include "gvirtus/communicators/EndpointFactory.h"

gvirtus::communicators::Endpoint_Rdma::Endpoint_Rdma(const std::string &endp_suite, const std::string &endp_protocol,
                                                     const std::string &endp_address, const std::string &endp_port) {
    suite(endp_suite);
    protocol(endp_protocol);
    address(endp_address);
    port(endp_port);
}

gvirtus::communicators::Endpoint &gvirtus::communicators::Endpoint_Rdma::suite(const std::string &suite) {
    std::regex pattern{R"([[:alpha:]]+(-[[:alpha:]]+)?)"};

    std::smatch matches;

    std::regex_search(suite, matches, pattern);

    if (suite == matches[0]) _suite = suite;

    return *this;
}


gvirtus::communicators::Endpoint &gvirtus::communicators::Endpoint_Rdma::protocol(const std::string &protocol) {
    std::regex pattern{R"([[:alpha:]]*)"};

    std::smatch matches;

    std::regex_search(protocol, matches, pattern);

    if (protocol == matches[0]) _protocol = protocol;

    return *this;
}

gvirtus::communicators::Endpoint_Rdma &gvirtus::communicators::Endpoint_Rdma::address(const std::string &address) {
  // IPv4 literal or host name. Anything else is a configuration error and must
  // not silently leave the endpoint without an address.
  // Never destroyed: a program may connect during exit().
  static const auto &pattern = *new std::regex(R"(^[[:alnum:]]([[:alnum:]_.-]*[[:alnum:]])?$)");
  if (address.size() > 255 || !std::regex_match(address, pattern))
    throw std::string("Endpoint_Rdma: invalid server_address '") + address + "'.";
  _address = address;
  return *this;
}

gvirtus::communicators::Endpoint_Rdma &gvirtus::communicators::Endpoint_Rdma::port(const std::string &port) {
  static const auto &pattern = *new std::regex(R"(^[0-9]{1,5}$)");
  if (!std::regex_match(port, pattern) || std::stoi(port) < 1 || std::stoi(port) > 65535)
    throw std::string("Endpoint_Rdma: invalid port '") + port + "'.";
  _port = static_cast<std::uint16_t>(std::stoi(port));
  return *this;
}

void gvirtus::communicators::from_json(const nlohmann::json &j, Endpoint_Rdma &end) {
    auto el = j["communicator"][EndpointFactory::index()]["endpoint"];

    end.suite(el.at("suite"));
    end.protocol(el.at("protocol"));
    end.address(el.at("server_address"));
    const auto &port = el.at("port");
  // Both "9999" and 9999 are accepted.
  end.port(port.is_number() ? std::to_string(port.get<int>()) : port.get<std::string>());
}
