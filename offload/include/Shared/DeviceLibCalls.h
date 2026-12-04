//===-------- DeviceLibCalls.h - Device library call wire format ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Wire format of the device library calls supported by the deviceLibCall
// interface. This interface allows libomptarget to forward calls to vendor
// device libraries (e.g. FFT libraries) to the plugin that manages the target
// device. On proxy plugins (e.g. the MPI proxy) the payloads below are what
// travels through the wire, so every structure must have a stable, fixed
// layout and only contain fixed-width fields.
//
// Device pointers inside the payloads are opaque values that must be valid on
// the process that ultimately executes the call.
//
//===----------------------------------------------------------------------===//

#ifndef _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_
#define _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_

#include <cstddef>
#include <cstdint>

/// Identifier of a device library accessible through the deviceLibCall
/// interface.
enum class DeviceLibIdTy : uint32_t {
  FFT = 0,
};

/// Identifiers of the FFT routines. The values are part of the wire format
/// and must never change.
enum class DeviceFFTCallTy : uint32_t {
  PLAN_MANY = 0, // Create a batched plan with explicit strides.
  EXEC_C2C = 1,  // Execute a complex-to-complex transform.
  DESTROY = 2,   // Destroy a plan.
};

/// Fixed part of the FFT PLAN_MANY payload. The header is followed by, in
/// this order:
///   - int32_t N[Rank]
///   - int32_t InEmbed[Rank], if HasInEmbed != 0
///   - int32_t OutEmbed[Rank], if HasOutEmbed != 0
struct DeviceFFTPlanManyHeaderTy {
  uint64_t ResultSize; ///< Size of the expected result (for validation).
  int32_t Rank;        ///< Dimensionality of the transform.
  int32_t Type;        ///< ompx_device_fft_type value.
  int32_t Batch;       ///< Number of transforms in the batch.
  int32_t IStride;     ///< Input element stride.
  int32_t IDist;       ///< Input batch distance.
  int32_t OStride;     ///< Output element stride.
  int32_t ODist;       ///< Output batch distance.
  uint32_t HasInEmbed; ///< Whether the input embedding array is present.
  uint32_t HasOutEmbed; ///< Whether the output embedding array is present.
};

/// Payload of the FFT EXEC_C2C call.
struct DeviceFFTExecC2CPayloadTy {
  uint64_t Plan;     ///< Opaque plan handle.
  void *In;          ///< Device pointer of the input buffer.
  void *Out;         ///< Device pointer of the output buffer.
  int32_t Direction; ///< OMPX_DEVICE_FFT_FORWARD or OMPX_DEVICE_FFT_INVERSE.
  uint32_t Reserved; ///< Padding, must be zero.
};

/// Payload of the FFT DESTROY call.
struct DeviceFFTDestroyPayloadTy {
  uint64_t Plan; ///< Opaque plan handle.
};

/// Size in bytes of the trailing arrays of a PLAN_MANY payload.
inline uint64_t
deviceFFTPlanManyPayloadSize(int32_t Rank, bool HasInEmbed, bool HasOutEmbed) {
  uint64_t Size = sizeof(DeviceFFTPlanManyHeaderTy) + sizeof(int32_t) * Rank;
  if (HasInEmbed)
    Size += sizeof(int32_t) * Rank;
  if (HasOutEmbed)
    Size += sizeof(int32_t) * Rank;
  return Size;
}

static_assert(sizeof(DeviceFFTPlanManyHeaderTy) == 48,
              "Unexpected DeviceFFTPlanManyHeaderTy layout");
static_assert(sizeof(DeviceFFTExecC2CPayloadTy) == 32,
              "Unexpected DeviceFFTExecC2CPayloadTy layout");
static_assert(sizeof(DeviceFFTDestroyPayloadTy) == 8,
              "Unexpected DeviceFFTDestroyPayloadTy layout");

#endif // _OMPTARGET_SHARED_DEVICE_LIB_CALLS_H_
