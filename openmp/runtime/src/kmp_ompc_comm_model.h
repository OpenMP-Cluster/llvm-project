//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef KMP_OMPC_COMM_MODEL_H
#define KMP_OMPC_COMM_MODEL_H

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace ompc {

struct CommunicationModel {
  double bandwidth = 1.0e9;
  double latency = 0.0;

  double threshold = 0.0;
  double large_bandwidth = 1.0e9;
  double large_latency = 0.0;

  static double read_parameter(const char *name,
                               double fallback,
                               bool positive) {
    const char *value = std::getenv(name);

    if (!value)
      return fallback;

    char *end = nullptr;
    double result = std::strtod(value, &end);

    if (end == value || *end != '\0' ||
        !std::isfinite(result) || result < 0.0 ||
        (positive && result == 0.0)) {
      std::fprintf(stderr,
                   "OMPC COMM MODEL: invalid %s=%s\n",
                   name, value);
      std::abort();
    }

    return result;
  }

  static CommunicationModel from_environment(int src, int dst) {
    CommunicationModel model;

    if (src == dst)
      return model;

    model.bandwidth = read_parameter(
        "OMPCLUSTER_DMDAS_BANDWIDTH", 1.0e9, true);

    model.latency = read_parameter(
        "OMPCLUSTER_DMDAS_LATENCY", 0.0, false);

    auto read_pair = [&](const char *key,
                         double fallback,
                         bool positive) {
      char name[128];

      std::snprintf(name, sizeof(name),
                    "OMPCLUSTER_DMDAS_%s_%d_%d",
                    key, src, dst);

      return read_parameter(name, fallback, positive);
    };

    model.bandwidth =
        read_pair("BANDWIDTH", model.bandwidth, true);

    model.latency =
        read_pair("LATENCY", model.latency, false);

    model.threshold =
        read_pair("THRESHOLD", 0.0, false);

    model.large_bandwidth =
        read_pair("LARGE_BANDWIDTH", model.bandwidth, true);

    model.large_latency =
        read_pair("LARGE_LATENCY", model.latency, false);

    return model;
  }

  double seconds(std::size_t bytes) const {
    const bool large =
        threshold > 0.0 &&
        static_cast<double>(bytes) > threshold;

    const double bw = large ? large_bandwidth : bandwidth;
    const double alpha = large ? large_latency : latency;

    return alpha + static_cast<double>(bytes) / bw;
  }
};

} // namespace ompc

#endif
