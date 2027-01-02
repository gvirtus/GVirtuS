#pragma once

#include <gvirtus/common/LD_Lib.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#include <stdlib.h> /* getenv */
#include "Communicator.h"
#include "Endpoint.h"
#include "Endpoint_Tcp.h"
#include "Endpoint_Rdma.h"

//#define DEBUG

namespace gvirtus::communicators {
    class CommunicatorFactory {
    public:
        static
        std::shared_ptr<common::LD_Lib<Communicator, std::shared_ptr<Endpoint>>>
        get_communicator(
                std::shared_ptr<Endpoint> end,
                bool secure = false
        ) {
#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator() called." << std::endl;
            std::cout << "CommunicatorFactory::get_communicator(): endpoint is: " << end->to_string() << std::endl;
#endif
            std::shared_ptr<common::LD_Lib<Communicator, std::shared_ptr<Endpoint>>> dl;

            std::string gvirtus_home = CommunicatorFactory::getGVirtuSHome();

#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator(): found gvirtus home: " << gvirtus_home << std::endl;
#endif

            // Supported unsecure communicators
            std::vector<std::string> unsecureMatches = {"tcp",
                                                        "http",
                                                        "oldtcp",
                                                        "ws",
                                                        "ib",
                                                        "ucx"
            };

            // Supported secure communicators
            std::vector<std::string> secureMatches = {"https",
                                                      "wss"
            };

            // Is the desired communicator a secure communicator?
            if (not secure) {
                // No, then search it into the supported unsecure communicators vector
                auto foundIt = std::find(unsecureMatches.begin(), unsecureMatches.end(), end->protocol());
                // Is the desired communicator supported?
                if (foundIt == unsecureMatches.end()) {
                    // No, then throw an exception.
                    throw std::string("Unsecure communicator not supported: ") + end->protocol();
                }
            }
            else {
                // Yes, then search it into the supported secure communicators vector
                auto foundIt = std::find(secureMatches.begin(), secureMatches.end(), end->protocol());
                // Is the desired communicator supported?
                if (foundIt == secureMatches.end()) {
                    // No, then throw an exception.
                    throw std::string("Secure communicator not supported: ") + end->protocol();
                }
            }

#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator(): found protocol: " << end->protocol() << std::endl;
#endif

            std::string dl_string = gvirtus_home + "/lib/libgvirtus-communicators-" + end->protocol() + common::kLibrarySuffix;

#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator(): dl_string: " << dl_string << std::endl;
#endif
            if (end->protocol() == "ucx") {
                // Read when the library is loaded. In a client the CUDA libraries are those of GVirtuS: UCX must not
                // call them to look for devices, and has nothing to do with the memory of the GPU in the server either.
                setenv("UCX_MODULES", "^cuda,gda,gdrcopy,rocm,ze", 0);
                setenv("UCX_ERROR_SIGNALS", "", 0);  // page faults belong to GVirtuS and to the program
                setenv("UCX_KEEPALIVE_INTERVAL", "4s", 0);  // instead of 20: a dead peer must not be waited for
                setenv("UCX_RC_TIMEOUT", "250ms", 0);       // instead of 1 s, seven times or more
                setenv("UCX_TLS", "^ud,dc", 0);             // made for many peers: slow to open, and to see a dead one
                setenv("UCX_CM_REUSEADDR", "y", 0);         // the next client uses the same port
                setenv("UCX_LOG_LEVEL", "error", 0);
                setenv("UCX_WARN_UNUSED_ENV_VARS", "n", 0);
            }
            // dl is a ptr to an LD_Lib<Communicator, *Endpoint>
            dl =
                    std::make_shared<
                            common::LD_Lib<
                                    Communicator,
                                    std::shared_ptr<Endpoint>
                            >
                    >
                    (dl_string , "create_communicator");

#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator(): made dl" << std::endl;
#endif

            dl->build_obj(end);

#ifdef DEBUG
            std::cout << "CommunicatorFactory::get_communicator() ended" << std::endl;
#endif
            return dl;
        }

    private:
        static std::string getEnvVar(std::string const &key) {
            char *val = getenv(key.c_str());
            return val == NULL ? std::string("") : std::string(val);
        }

        static std::string getGVirtuSHome() {
            std::string gvirtus_home = CommunicatorFactory::getEnvVar("GVIRTUS_HOME");
#ifdef GVIRTUS_HOME
            if (gvirtus_home.empty()) gvirtus_home = GVIRTUS_HOME;
#endif
            return gvirtus_home;
        }
    };
}  // namespace gvirtus::communicators
