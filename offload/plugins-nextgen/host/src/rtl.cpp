//===-RTLs/generic-64bit/src/rtl.cpp - Target RTLs Implementation - C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// RTL NextGen for generic 64-bit machine
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <ffi.h>
#include <string>
#include <time.h>
#include <unistd.h>
#include <unordered_map>

#include "Shared/Debug.h"
#include "Shared/Environment.h"
#include "Utils/ELF.h"

#include "GlobalHandler.h"
#include "OpenMP/OMPT/Callback.h"
#include "PluginInterface.h"
#include "ompx_device_fft.h"
#include <mutex>
#include <limits>
#include <vector>
#include <cinttypes>
#include "omptarget.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Frontend/OpenMP/OMPDeviceConstants.h"
#include "llvm/Frontend/OpenMP/OMPGridValues.h"
#include "llvm/Support/DynamicLibrary.h"

#if !defined(__BYTE_ORDER__) || !defined(__ORDER_LITTLE_ENDIAN__) ||           \
    !defined(__ORDER_BIG_ENDIAN__)
#error "Missing preprocessor definitions for endianness detection."
#endif

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define LITTLEENDIAN_CPU
#elif defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define BIGENDIAN_CPU
#endif

// The number of devices in this plugin.
#define NUM_DEVICES 1

namespace llvm {
namespace omp {
namespace target {
namespace plugin {

/// Forward declarations for all specialized data structures.
struct GenELF64KernelTy;
struct GenELF64DeviceTy;
struct GenELF64PluginTy;

using llvm::sys::DynamicLibrary;
using namespace error;

/// Class implementing kernel functionalities for GenELF64.
struct GenELF64KernelTy : public GenericKernelTy {
  /// Construct the kernel with a name and an execution mode.
  GenELF64KernelTy(const char *Name) : GenericKernelTy(Name), Func(nullptr) {}

  /// Initialize the kernel.
  Error initImpl(GenericDeviceTy &Device, DeviceImageTy &Image) override {
    // Functions have zero size.
    GlobalTy Global(getName(), 0);

    // Get the metadata (address) of the kernel function.
    GenericGlobalHandlerTy &GHandler = Device.Plugin.getGlobalHandler();
    if (auto Err = GHandler.getGlobalMetadataFromDevice(Device, Image, Global))
      return Err;

    // Check that the function pointer is valid.
    if (!Global.getPtr())
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "invalid function for kernel %s", getName());

    // Save the function pointer.
    Func = (void (*)())Global.getPtr();

    KernelEnvironment.Configuration.ExecMode = OMP_TGT_EXEC_MODE_GENERIC;
    KernelEnvironment.Configuration.MayUseNestedParallelism = /*Unknown=*/2;
    KernelEnvironment.Configuration.UseGenericStateMachine = /*Unknown=*/2;

    // Set the maximum number of threads to a single.
    MaxNumThreads = 1;
    return Plugin::success();
  }

  /// Launch the kernel using the libffi.
  Error launchImpl(GenericDeviceTy &GenericDevice, uint32_t NumThreads[3],
                   uint32_t NumBlocks[3], KernelArgsTy &KernelArgs,
                   KernelLaunchParamsTy LaunchParams,
                   AsyncInfoWrapperTy &AsyncInfoWrapper) const override {
    // Create a vector of ffi_types, one per argument.
    SmallVector<ffi_type *, 16> ArgTypes(KernelArgs.NumArgs, &ffi_type_pointer);
    ffi_type **ArgTypesPtr = (ArgTypes.size()) ? &ArgTypes[0] : nullptr;

    // Prepare the cif structure before running the kernel function.
    ffi_cif Cif;
    ffi_status Status = ffi_prep_cif(&Cif, FFI_DEFAULT_ABI, KernelArgs.NumArgs,
                                     &ffi_type_void, ArgTypesPtr);
    if (Status != FFI_OK)
      return Plugin::error(ErrorCode::UNKNOWN, "error in ffi_prep_cif: %d",
                           Status);

    // Call the kernel function through libffi.
    long Return;

    static std::atomic<int> ActiveKernels{0};
    static std::atomic<int> MaxActiveKernels{0};

    int active = ActiveKernels.fetch_add(1) + 1;

    int current_max = MaxActiveKernels.load();

    while (active > current_max &&
           !MaxActiveKernels.compare_exchange_weak(current_max, active)) {
    }

    /*printf(
        "KERNEL CONCURRENCY START "
        "pid=%d device=%d active=%d max=%d\n",
        static_cast<int>(getpid()),
        GenericDevice.getDeviceId(),
        active,
        MaxActiveKernels.load());

    fflush(stdout);*/

    struct timespec Start, End;
    clock_gettime(CLOCK_MONOTONIC, &Start);

    ffi_call(&Cif, Func, &Return, (void **)LaunchParams.Ptrs);

    clock_gettime(CLOCK_MONOTONIC, &End);

    active = ActiveKernels.fetch_sub(1) - 1;

    /*printf(
        "KERNEL CONCURRENCY end "
        "pid=%d device=%d active=%d max=%d\n",
        static_cast<int>(getpid()),
        GenericDevice.getDeviceId(),
        active,
        MaxActiveKernels.load());*/

    fflush(stdout);

    double KernelTime =
        (End.tv_sec - Start.tv_sec) + (End.tv_nsec - Start.tv_nsec) / 1e9;

    // Store the real synchronous CPU kernel execution time.
    __tgt_async_info *AsyncInfoPtr = AsyncInfoWrapper;

    if (AsyncInfoPtr)
      AsyncInfoPtr->KernelExecutionTime = KernelTime;

    return Plugin::success();
  }

private:
  /// The kernel function to execute.
  void (*Func)(void);
};

/// Class implementing the GenELF64 device images properties.
struct GenELF64DeviceImageTy : public DeviceImageTy {
  /// Create the GenELF64 image with the id and the target image pointer.
  GenELF64DeviceImageTy(int32_t ImageId, GenericDeviceTy &Device,
                        const __tgt_device_image *TgtImage)
      : DeviceImageTy(ImageId, Device, TgtImage), DynLib() {}

  /// Getter and setter for the dynamic library.
  DynamicLibrary &getDynamicLibrary() { return DynLib; }
  void setDynamicLibrary(const DynamicLibrary &Lib) { DynLib = Lib; }

private:
  /// The dynamic library that loaded the image.
  DynamicLibrary DynLib;
};

/// Class implementing the device functionalities for GenELF64.

/// CPU implementation of the OMPX complex FFT interface.
/// FFTW is loaded lazily, without a mandatory link-time dependency.
class HostFFTSupportTy {
  using PlanFn = void *(*)(int, const int *, int, void *,
                          const int *, int, int, void *,
                          const int *, int, int, int, unsigned);
  using ExecFn = void (*)(void *, void *, void *);
  using DestroyFn = void (*)(void *);

  struct Backend {
    DynamicLibrary Library;
    PlanFn Plan = nullptr;
    ExecFn Exec = nullptr;
    DestroyFn Destroy = nullptr;
  };

  struct Entry {
    void *Forward;
    void *Inverse;
    Backend *Lib;
  };

  Backend Float, Double;
  std::mutex Mutex;
  std::unordered_map<uint64_t, Entry> Plans;
  uint64_t NextHandle = 1;

  static std::mutex &plannerMutex() {
    static std::mutex M;
    return M;
  }

  Error load(Backend &B, bool IsDouble) {
    if (B.Plan && B.Exec && B.Destroy)
      return Plugin::success();

    const char *Name =
        IsDouble ? "libfftw3.so.3" : "libfftw3f.so.3";
    std::string Prefix = IsDouble ? "fftw_" : "fftwf_";
    std::string Message;

    B.Library = DynamicLibrary::getPermanentLibrary(Name, &Message);
    if (!B.Library.isValid())
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "cannot load %s: %s",
                           Name, Message.c_str());

    auto Resolve = [&](const char *Suffix) {
      return B.Library.getAddressOfSymbol(
          (Prefix + Suffix).c_str());
    };

    B.Plan = reinterpret_cast<PlanFn>(Resolve("plan_many_dft"));
    B.Exec = reinterpret_cast<ExecFn>(Resolve("execute_dft"));
    B.Destroy = reinterpret_cast<DestroyFn>(Resolve("destroy_plan"));

    if (!B.Plan || !B.Exec || !B.Destroy)
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "missing FFTW symbols");

    return Plugin::success();
  }

public:
  ~HostFFTSupportTy() { clear(); }

  void clear() {
    std::lock_guard<std::mutex> Lock(Mutex);
    std::lock_guard<std::mutex> PlannerLock(plannerMutex());

    for (auto &P : Plans) {
      P.second.Lib->Destroy(P.second.Forward);
      P.second.Lib->Destroy(P.second.Inverse);
    }
    Plans.clear();
  }

  Error call(DeviceFFTCallTy CallId, const void *Payload,
             uint64_t PayloadSize, void *Result,
             uint64_t ResultSize) {
    std::lock_guard<std::mutex> Lock(Mutex);

    switch (CallId) {
    case DeviceFFTCallTy::PLAN_MANY: {
      if (!Payload ||
          PayloadSize < sizeof(DeviceFFTPlanManyHeaderTy) ||
          !Result || ResultSize != sizeof(uint64_t))
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW plan payload");

      const auto &H =
          *static_cast<const DeviceFFTPlanManyHeaderTy *>(Payload);

      if (H.Rank < 1 || H.Rank > 3 || H.Batch <= 0 ||
          H.HasInEmbed > 1 || H.HasOutEmbed > 1 ||
          PayloadSize != deviceFFTPlanManyPayloadSize(
              H.Rank, H.HasInEmbed, H.HasOutEmbed))
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW plan dimensions");

      bool IsDouble = H.Type == OMPX_DEVICE_FFT_Z2Z;
      if (!IsDouble && H.Type != OMPX_DEVICE_FFT_C2C)
        return Plugin::error(ErrorCode::UNSUPPORTED,
                             "FFTW requires complex transforms");

      const int *N = reinterpret_cast<const int *>(
          static_cast<const char *>(Payload) + sizeof(H));

      const int *Cursor = N + H.Rank;
      const int *InEmbed = H.HasInEmbed ? Cursor : nullptr;
      if (H.HasInEmbed)
        Cursor += H.Rank;
      const int *OutEmbed = H.HasOutEmbed ? Cursor : nullptr;

      size_t Points = 1;
      for (int I = 0; I < H.Rank; ++I) {
        if (N[I] <= 0 ||
            Points > size_t(std::numeric_limits<int>::max()) / N[I])
          return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                               "invalid FFTW transform size");

        if ((InEmbed && InEmbed[I] != N[I]) ||
            (OutEmbed && OutEmbed[I] != N[I]))
          return Plugin::error(ErrorCode::UNSUPPORTED,
                               "non-contiguous FFTW embedding");

        Points *= N[I];
      }

      if (H.IStride != 1 || H.OStride != 1 ||
          H.IDist != int(Points) || H.ODist != int(Points))
        return Plugin::error(ErrorCode::UNSUPPORTED,
                             "non-contiguous FFTW layout");

      Backend &B = IsDouble ? Double : Float;
      if (auto Err = load(B, IsDouble))
        return Err;

      size_t ElementSize =
          IsDouble ? 2 * sizeof(double) : 2 * sizeof(float);

      if (Points > std::numeric_limits<size_t>::max() /
                       size_t(H.Batch) / ElementSize)
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "FFTW allocation overflow");

      size_t Bytes = Points * size_t(H.Batch) * ElementSize;
      void *Scratch = std::malloc(Bytes);

      if (!Scratch)
        return Plugin::error(ErrorCode::OUT_OF_RESOURCES,
                             "FFTW scratch allocation failed");

      // FFTW_ESTIMATE | FFTW_UNALIGNED:
      // planning must not overwrite data, and execution must accept
      // the alignment of ordinary target allocations.
      constexpr unsigned Flags = (1U << 6) | (1U << 1);

      std::lock_guard<std::mutex> PlannerLock(plannerMutex());

      auto MakePlan = [&](int Direction) {
        return B.Plan(H.Rank, N, H.Batch,
                      Scratch, N, 1, int(Points),
                      Scratch, N, 1, int(Points),
                      Direction, Flags);
      };

      void *Forward = MakePlan(-1);
      void *Inverse = MakePlan(+1);

      std::free(Scratch);

      if (!Forward || !Inverse) {
        if (Forward)
          B.Destroy(Forward);
        if (Inverse)
          B.Destroy(Inverse);
        return Plugin::error(ErrorCode::BACKEND_FAILURE,
                             "FFTW plan creation failed");
      }

      uint64_t Handle = NextHandle++;
      Plans.emplace(Handle, Entry{Forward, Inverse, &B});
      *static_cast<uint64_t *>(Result) = Handle;
      return Plugin::success();
    }

    case DeviceFFTCallTy::EXEC_C2C: {
      if (!Payload ||
          PayloadSize != sizeof(DeviceFFTExecC2CPayloadTy) ||
          ResultSize != 0)
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW execution payload");

      const auto &P =
          *static_cast<const DeviceFFTExecC2CPayloadTy *>(Payload);

      auto It = Plans.find(P.Plan);
      if (It == Plans.end() || !P.In || !P.Out)
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW execution arguments");

      if (P.In != P.Out)
        return Plugin::error(ErrorCode::UNSUPPORTED,
                             "FFTW requires in-place execution");

      void *Plan = nullptr;
      if (P.Direction == OMPX_DEVICE_FFT_FORWARD)
        Plan = It->second.Forward;
      else if (P.Direction == OMPX_DEVICE_FFT_INVERSE)
        Plan = It->second.Inverse;
      else
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW direction");

      It->second.Lib->Exec(Plan, P.In, P.Out);
      return Plugin::success();
    }

    case DeviceFFTCallTy::DESTROY: {
      if (!Payload ||
          PayloadSize != sizeof(DeviceFFTDestroyPayloadTy) ||
          ResultSize != 0)
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW destroy payload");

      const auto &P =
          *static_cast<const DeviceFFTDestroyPayloadTy *>(Payload);

      auto It = Plans.find(P.Plan);
      if (It == Plans.end())
        return Plugin::error(ErrorCode::INVALID_ARGUMENT,
                             "invalid FFTW plan handle");

      std::lock_guard<std::mutex> PlannerLock(plannerMutex());
      It->second.Lib->Destroy(It->second.Forward);
      It->second.Lib->Destroy(It->second.Inverse);
      Plans.erase(It);
      return Plugin::success();
    }
    }

    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "unsupported FFTW operation");
  }
};

struct GenELF64DeviceTy : public GenericDeviceTy {
  HostFFTSupportTy FFTSupport;

  /// Create the device with a specific id.
  GenELF64DeviceTy(GenericPluginTy &Plugin, int32_t DeviceId,
                   int32_t NumDevices)
      : GenericDeviceTy(Plugin, DeviceId, NumDevices, GenELF64GridValues) {}

  ~GenELF64DeviceTy() {}

  /// Initialize the device, which is a no-op
  Error initImpl(GenericPluginTy &Plugin) override { return Plugin::success(); }

  /// Deinitialize the device, which is a no-op
  Error deinitImpl() override {
    FFTSupport.clear();
    return Plugin::success();
  }

  /// See GenericDeviceTy::getComputeUnitKind().
  std::string getComputeUnitKind() const override { return "generic-64bit"; }

  /// Construct the kernel for a specific image on the device.
  Expected<GenericKernelTy &> constructKernel(const char *Name) override {
    // Allocate and construct the kernel.
    GenELF64KernelTy *GenELF64Kernel = Plugin.allocate<GenELF64KernelTy>();
    if (!GenELF64Kernel)
      return Plugin::error(ErrorCode::OUT_OF_RESOURCES,
                           "failed to allocate memory for GenELF64 kernel");

    new (GenELF64Kernel) GenELF64KernelTy(Name);

    return *GenELF64Kernel;
  }

  /// ELF64 device returns its device type as CPU_DEVICE
  DeviceType getDeviceType() const override { return DeviceType::CPU_DEVICE; }

  /// Set the current context to this device, which is a no-op.
  Error setContext() override { return Plugin::success(); }

  Error deviceLibCallImpl(
      DeviceLibIdTy LibId, uint32_t CallId, void *Payload,
      uint64_t PayloadSize, void *Result, uint64_t ResultSize,
      AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    if (LibId != DeviceLibIdTy::FFT)
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "unsupported host device library");

    return FFTSupport.call(static_cast<DeviceFFTCallTy>(CallId),
                           Payload, PayloadSize, Result, ResultSize);
  }


  /// Load the binary image into the device and allocate an image object.
  Expected<DeviceImageTy *> loadBinaryImpl(const __tgt_device_image *TgtImage,
                                           int32_t ImageId) override {
    // Allocate and initialize the image object.
    GenELF64DeviceImageTy *Image = Plugin.allocate<GenELF64DeviceImageTy>();
    new (Image) GenELF64DeviceImageTy(ImageId, *this, TgtImage);

    // Create a temporary file.
    char TmpFileName[] = "/tmp/tmpfile_XXXXXX";
    int TmpFileFd = mkstemp(TmpFileName);
    if (TmpFileFd == -1)
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to create tmpfile for loading target image");

    // Open the temporary file.
    FILE *TmpFile = fdopen(TmpFileFd, "wb");
    if (!TmpFile)
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to open tmpfile %s for loading target image",
                           TmpFileName);

    // Write the image into the temporary file.
    size_t Written = fwrite(Image->getStart(), Image->getSize(), 1, TmpFile);
    if (Written != 1)
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to write target image to tmpfile %s",
                           TmpFileName);

    // Close the temporary file.
    int Ret = fclose(TmpFile);
    if (Ret)
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to close tmpfile %s with the target image",
                           TmpFileName);

    // Load the temporary file as a dynamic library.
    std::string ErrMsg;
    DynamicLibrary DynLib =
        DynamicLibrary::getPermanentLibrary(TmpFileName, &ErrMsg);

    // Check if the loaded library is valid.
    if (!DynLib.isValid())
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "failed to load target image: %s", ErrMsg.c_str());

    // Save a reference of the image's dynamic library.
    Image->setDynamicLibrary(DynLib);

    return Image;
  }

  /// Allocate memory. Use std::malloc in all cases.
  void *allocate(size_t Size, void *, TargetAllocTy Kind) override {
    if (Size == 0)
      return nullptr;

    void *MemAlloc = nullptr;
    switch (Kind) {
    case TARGET_ALLOC_DEFAULT:
    case TARGET_ALLOC_DEVICE:
    case TARGET_ALLOC_HOST:
    case TARGET_ALLOC_SHARED:
    case TARGET_ALLOC_DEVICE_NON_BLOCKING:
      MemAlloc = std::malloc(Size);
      break;
    }
    return MemAlloc;
  }

  /// Free the memory. Use std::free in all cases.
  int free(void *TgtPtr, TargetAllocTy Kind) override {
    std::free(TgtPtr);
    return OFFLOAD_SUCCESS;
  }

  /// This plugin does nothing to lock buffers. Do not return an error, just
  /// return the same pointer as the device pointer.
  Expected<void *> dataLockImpl(void *HstPtr, int64_t Size) override {
    return HstPtr;
  }

  /// Nothing to do when unlocking the buffer.
  Error dataUnlockImpl(void *HstPtr) override { return Plugin::success(); }

  /// Indicate that the buffer is not pinned.
  Expected<bool> isPinnedPtrImpl(void *HstPtr, void *&BaseHstPtr,
                                 void *&BaseDevAccessiblePtr,
                                 size_t &BaseSize) const override {
    return false;
  }

  /// Submit data to the device (host to device transfer).
  Error dataSubmitImpl(void *TgtPtr, const void *HstPtr, int64_t Size,
                       AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    std::memcpy(TgtPtr, HstPtr, Size);
    return Plugin::success();
  }

  /// Retrieve data from the device (device to host transfer).
  Error dataRetrieveImpl(void *HstPtr, const void *TgtPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper) override {

    std::memcpy(HstPtr, TgtPtr, Size);

    return Plugin::success();
  }

  /// Exchange data between two devices within the plugin. This function is not
  /// supported in this plugin.
  Error dataExchangeImpl(const void *SrcPtr, GenericDeviceTy &DstGenericDevice,
                         void *DstPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    // This function should never be called because the function
    // GenELF64PluginTy::isDataExchangable() returns false.
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "dataExchangeImpl not supported");
  }

  /// All functions are already synchronous. No need to do anything on this
  /// synchronization function.
  Error synchronizeImpl(__tgt_async_info &AsyncInfo) override {
    return Plugin::success();
  }

  /// All functions are already synchronous. No need to do anything on this
  /// query function.
  Error queryAsyncImpl(__tgt_async_info &AsyncInfo) override {
    return Plugin::success();
  }

  /// This plugin does not support interoperability
  Error initAsyncInfoImpl(AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "initAsyncInfoImpl not supported");
  }

  /// This plugin does not support interoperability
  Error initDeviceInfoImpl(__tgt_device_info *DeviceInfo) override {
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "initDeviceInfoImpl not supported");
  }

  /// This plugin does not support the event API. Do nothing without failing.
  Error createEventImpl(void **EventPtrStorage) override {
    *EventPtrStorage = nullptr;
    return Plugin::success();
  }
  Error destroyEventImpl(void *EventPtr) override { return Plugin::success(); }
  Error recordEventImpl(void *EventPtr,
                        AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    return Plugin::success();
  }
  Error waitEventImpl(void *EventPtr,
                      AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    return Plugin::success();
  }
  Error syncEventImpl(void *EventPtr) override { return Plugin::success(); }

  /// Print information about the device.
  Error obtainInfoImpl(InfoQueueTy &Info) override {
    Info.add("Device Type", "Generic-elf-64bit");
    return Plugin::success();
  }

  /// This plugin should not setup the device environment or memory pool.
  virtual bool shouldSetupDeviceEnvironment() const override { return false; };
  virtual bool shouldSetupDeviceMemoryPool() const override { return false; };

  /// Getters and setters for stack size and heap size not relevant.
  Error getDeviceStackSize(uint64_t &Value) override {
    Value = 0;
    return Plugin::success();
  }
  Error setDeviceStackSize(uint64_t Value) override {
    return Plugin::success();
  }
  Error getDeviceHeapSize(uint64_t &Value) override {
    Value = 0;
    return Plugin::success();
  }
  Error setDeviceHeapSize(uint64_t Value) override { return Plugin::success(); }

private:
  /// Grid values for Generic ELF64 plugins.
  static constexpr GV GenELF64GridValues = {
      1, // GV_Slot_Size
      1, // GV_Warp_Size
      1, // GV_Max_Teams
      1, // GV_Default_Num_Teams
      1, // GV_SimpleBufferSize
      1, // GV_Max_WG_Size
      1, // GV_Default_WG_Size
  };
};

class GenELF64GlobalHandlerTy final : public GenericGlobalHandlerTy {
public:
  Error getGlobalMetadataFromDevice(GenericDeviceTy &GenericDevice,
                                    DeviceImageTy &Image,
                                    GlobalTy &DeviceGlobal) override {
    const char *GlobalName = DeviceGlobal.getName().data();
    GenELF64DeviceImageTy &GenELF64Image =
        static_cast<GenELF64DeviceImageTy &>(Image);

    // Get dynamic library that has loaded the device image.
    DynamicLibrary &DynLib = GenELF64Image.getDynamicLibrary();

    // Get the address of the symbol.
    void *Addr = DynLib.getAddressOfSymbol(GlobalName);
    if (Addr == nullptr) {
      return Plugin::error(ErrorCode::NOT_FOUND, "failed to load global '%s'",
                           GlobalName);
    }

    // Save the pointer to the symbol.
    DeviceGlobal.setPtr(Addr);

    return Plugin::success();
  }
};

/// Class implementing the plugin functionalities for GenELF64.
struct GenELF64PluginTy final : public GenericPluginTy {
  /// Create the GenELF64 plugin.
  GenELF64PluginTy() : GenericPluginTy(getTripleArch()) {}

  /// This class should not be copied.
  GenELF64PluginTy(const GenELF64PluginTy &) = delete;
  GenELF64PluginTy(GenELF64PluginTy &&) = delete;

  /// Initialize the plugin and return the number of devices.
  Expected<int32_t> initImpl() override {
#ifdef USES_DYNAMIC_FFI
    if (auto Err = Plugin::check(ffi_init(), "failed to initialize libffi"))
      return std::move(Err);
#endif

    return NUM_DEVICES;
  }

  /// Deinitialize the plugin.
  Error deinitImpl() override { return Plugin::success(); }

  /// Creates a generic ELF device.
  GenericDeviceTy *createDevice(GenericPluginTy &Plugin, int32_t DeviceId,
                                int32_t NumDevices) override {
    return new GenELF64DeviceTy(Plugin, DeviceId, NumDevices);
  }

  /// Creates a generic global handler.
  GenericGlobalHandlerTy *createGlobalHandler() override {
    return new GenELF64GlobalHandlerTy();
  }

  /// Get the ELF code to recognize the compatible binary images.
  uint16_t getMagicElfBits() const override {
    return utils::elf::getTargetMachine();
  }

  /// This plugin does not support exchanging data between two devices.
  bool isDataExchangable(int32_t SrcDeviceId, int32_t DstDeviceId) override {
    return false;
  }

  /// All images (ELF-compatible) should be compatible with this plugin.
  Expected<bool> isELFCompatible(uint32_t, StringRef) const override {
    return true;
  }

  Triple::ArchType getTripleArch() const override {
#if defined(__x86_64__)
    return llvm::Triple::x86_64;
#elif defined(__s390x__)
    return llvm::Triple::systemz;
#elif defined(__aarch64__)
#ifdef LITTLEENDIAN_CPU
    return llvm::Triple::aarch64;
#else
    return llvm::Triple::aarch64_be;
#endif
#elif defined(__powerpc64__)
#ifdef LITTLEENDIAN_CPU
    return llvm::Triple::ppc64le;
#else
    return llvm::Triple::ppc64;
#endif
#elif defined(__riscv) && (__riscv_xlen == 64)
    return llvm::Triple::riscv64;
#elif defined(__loongarch__) && (__loongarch_grlen == 64)
    return llvm::Triple::loongarch64;
#else
    return llvm::Triple::UnknownArch;
#endif
  }

  const char *getName() const override { return GETNAME(TARGET_NAME); }
};

template <typename... ArgsTy>
static Error Plugin::check(int32_t Code, const char *ErrMsg, ArgsTy... Args) {
  if (Code == 0)
    return Plugin::success();

  return Plugin::error(ErrorCode::UNKNOWN, ErrMsg, Args...,
                       std::to_string(Code).data());
}

} // namespace plugin
} // namespace target
} // namespace omp
} // namespace llvm

extern "C" {
llvm::omp::target::plugin::GenericPluginTy *createPlugin_host() {
  return new llvm::omp::target::plugin::GenELF64PluginTy();
}
}
