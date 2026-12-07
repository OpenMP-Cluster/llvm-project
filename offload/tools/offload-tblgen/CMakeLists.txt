##===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
##===----------------------------------------------------------------------===##

if(OMPC_PREBUILT_OFFLOAD_TABLEGEN)
  if(NOT EXISTS "${OMPC_PREBUILT_OFFLOAD_TABLEGEN}")
    message(FATAL_ERROR "Missing prebuilt offload-tblgen")
  endif()

  add_executable(offload-tblgen IMPORTED GLOBAL)

  set_target_properties(offload-tblgen PROPERTIES
    IMPORTED_LOCATION "${OMPC_PREBUILT_OFFLOAD_TABLEGEN}")

  set(OFFLOAD_TABLEGEN_EXE
    "${OMPC_PREBUILT_OFFLOAD_TABLEGEN}"
    CACHE INTERNAL "" FORCE)

  set(OFFLOAD_TABLEGEN_TARGET
    offload-tblgen CACHE INTERNAL "" FORCE)

  message(STATUS
    "Using prebuilt offload-tblgen: ${OFFLOAD_TABLEGEN_EXE}")
else()
include(TableGen)

set(LLVM_LINK_COMPONENTS Support)

add_tablegen(offload-tblgen OFFLOAD
  EXPORT OFFLOAD
  APIGen.cpp
  EntryPointGen.cpp
  MiscGen.cpp
  GenCommon.hpp
  Generators.hpp
  offload-tblgen.cpp
  PrintGen.cpp
  RecordTypes.hpp
  )

set(OFFLOAD_TABLEGEN_EXE "${OFFLOAD_TABLEGEN_EXE}" CACHE INTERNAL "")
set(OFFLOAD_TABLEGEN_TARGET "${OFFLOAD_TABLEGEN_TARGET}" CACHE INTERNAL "")

endif()
