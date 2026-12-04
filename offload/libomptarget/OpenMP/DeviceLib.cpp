//===--------- DeviceLib.cpp - Device library call API functions ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementations of the device library call API functions. These functions
// allow OpenMP target applications to execute vendor device library
// operations (e.g. FFTs) on any device managed by libomptarget, local or
// remote (via a proxy plugin), without depending on the vendor library
// directly.
//
//===----------------------------------------------------------------------===//

#include "PluginManager.h"
#include "device.h"
#include "omptarget.h"
#include "ompx_device_fft.h"

#include "OpenMP/InternalTypes.h"
#include "OpenMP/Mapping.h"
#include "OpenMP/OMPT/Interface.h"
#include "Shared/Debug.h"
#include "Shared/DeviceLibCalls.h"
#include "Shared/Profile.h"

#include <cinttypes>
#include <cstring>
#include <memory>

#ifdef OMPT_SUPPORT
using namespace llvm::omp::target::ompt;
#endif

namespace {
/// Convert an ompx_device_fft_type into the wire representation.
int32_t fftTypeToInt(ompx_device_fft_type Type) { return static_cast<int32_t>(Type); }
} // anonymous namespace

EXTERN int ompx_device_fft_plan_many(ompx_device_fft_handle *Plan, int Rank,
                                     const int *N, const int *InEmbed,
                                     int IStride, int IDist, const int *OutEmbed,
                                     int OStride, int ODist,
                                     ompx_device_fft_type Type, int Batch,
                                     int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_plan_many, device %d, rank %d, type %d, "
     "batch %d\n",
     DeviceNum, Rank, int(Type), Batch);

  if (!Plan || !N || Rank < 1 || Rank > 3 || Batch < 1 ||
      Type < OMPX_DEVICE_FFT_R2C || Type > OMPX_DEVICE_FFT_Z2Z) {
    REPORT("Call to ompx_device_fft_plan_many with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  const bool HasInEmbed = InEmbed != nullptr;
  const bool HasOutEmbed = OutEmbed != nullptr;
  const uint64_t PayloadSize =
      deviceFFTPlanManyPayloadSize(Rank, HasInEmbed, HasOutEmbed);

  auto PayloadBuffer = std::make_unique<char[]>(PayloadSize);
  auto &Header =
      *reinterpret_cast<DeviceFFTPlanManyHeaderTy *>(PayloadBuffer.get());

  Header.ResultSize = sizeof(uint64_t);
  Header.Rank = Rank;
  Header.Type = fftTypeToInt(Type);
  Header.Batch = Batch;
  Header.IStride = IStride;
  Header.IDist = IDist;
  Header.OStride = OStride;
  Header.ODist = ODist;
  Header.HasInEmbed = HasInEmbed;
  Header.HasOutEmbed = HasOutEmbed;

  int32_t *Cursor = reinterpret_cast<int32_t *>(PayloadBuffer.get() +
                                                sizeof(DeviceFFTPlanManyHeaderTy));
  std::memcpy(Cursor, N, sizeof(int32_t) * Rank);
  Cursor += Rank;
  if (HasInEmbed) {
    std::memcpy(Cursor, InEmbed, sizeof(int32_t) * Rank);
    Cursor += Rank;
  }
  if (HasOutEmbed)
    std::memcpy(Cursor, OutEmbed, sizeof(int32_t) * Rank);

  uint64_t Handle = OMPX_DEVICE_FFT_INVALID_HANDLE;
  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::PLAN_MANY),
      PayloadBuffer.get(), PayloadSize, &Handle, sizeof(Handle), AsyncInfo);
  if (Rc != OFFLOAD_SUCCESS)
    return Rc;

  *Plan = Handle;
  DP("ompx_device_fft_plan_many returns handle %" PRIu64 "\n", Handle);
  return OFFLOAD_SUCCESS;
}

EXTERN int ompx_device_fft_exec_c2c(ompx_device_fft_handle Plan, void *In,
                                    void *Out, int Direction, int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_exec_c2c, device %d, plan %" PRIu64
     ", direction %d\n",
     DeviceNum, Plan, Direction);

  if (Plan == OMPX_DEVICE_FFT_INVALID_HANDLE || !In || !Out ||
      (Direction != OMPX_DEVICE_FFT_FORWARD &&
       Direction != OMPX_DEVICE_FFT_INVERSE)) {
    REPORT("Call to ompx_device_fft_exec_c2c with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  DeviceFFTExecC2CPayloadTy Payload;
  Payload.Plan = Plan;
  Payload.In = In;
  Payload.Out = Out;
  Payload.Direction = Direction;
  Payload.Reserved = 0;

  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::EXEC_C2C), &Payload,
      sizeof(Payload), /*Result=*/nullptr, /*ResultSize=*/0, AsyncInfo);

  DP("ompx_device_fft_exec_c2c returns %d\n", Rc);
  return Rc;
}

EXTERN int ompx_device_fft_destroy(ompx_device_fft_handle Plan,
                                   int DeviceNum) {
  TIMESCOPE();
  OMPT_IF_BUILT(ReturnAddressSetterRAII RA(__builtin_return_address(0)));
  DP("Call to ompx_device_fft_destroy, device %d, plan %" PRIu64 "\n",
     DeviceNum, Plan);

  if (Plan == OMPX_DEVICE_FFT_INVALID_HANDLE) {
    REPORT("Call to ompx_device_fft_destroy with invalid arguments\n");
    return OFFLOAD_FAIL;
  }

  auto DeviceOrErr = PM->getDevice(DeviceNum);
  if (!DeviceOrErr)
    FATAL_MESSAGE(DeviceNum, "%s", toString(DeviceOrErr.takeError()).c_str());

  DeviceFFTDestroyPayloadTy Payload;
  Payload.Plan = Plan;

  AsyncInfoTy AsyncInfo(*DeviceOrErr);
  int Rc = DeviceOrErr->deviceLibCall(
      DeviceLibIdTy::FFT, uint32_t(DeviceFFTCallTy::DESTROY), &Payload,
      sizeof(Payload), /*Result=*/nullptr, /*ResultSize=*/0, AsyncInfo);

  DP("ompx_device_fft_destroy returns %d\n", Rc);
  return Rc;
}
