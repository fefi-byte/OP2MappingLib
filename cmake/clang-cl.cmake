# Cross toolchain for Forgejo Actions: clang-cl (MSVC ABI) builds the Windows
# op2maplib.dll on Linux. CRT and Windows SDK come from "xwin splat"
# (default /opt/xwin). Pick the architecture with -DOML_ARCH=x86 or x64.
#
# Cross-Toolchain fuer Forgejo Actions: clang-cl baut die Windows-DLL unter
# Linux; Architektur per -DOML_ARCH=x86|x64, CRT/SDK aus /opt/xwin.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_VERSION 10.0)

# try_compile runs need the same settings.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES OML_ARCH XWIN_DIR)

if(NOT OML_ARCH)
  set(OML_ARCH x86)
endif()
if(NOT XWIN_DIR)
  set(XWIN_DIR "/opt/xwin")
endif()

if(OML_ARCH STREQUAL "x64")
  set(CMAKE_SYSTEM_PROCESSOR AMD64)
  set(_target x86_64-pc-windows-msvc)
  set(_libarch x86_64)
  set(_arch "")
elseif(OML_ARCH STREQUAL "x86")
  set(CMAKE_SYSTEM_PROCESSOR X86)
  set(_target i686-pc-windows-msvc)
  set(_libarch x86)
  # clang-cl defaults to x87 floating point on 32-bit; MSVC uses SSE2. x87
  # rounds differently and breaks the golden hashes of the learned generator.
  set(_arch "/arch:SSE2")
else()
  message(FATAL_ERROR "OML_ARCH must be x86 or x64, not '${OML_ARCH}'")
endif()

find_program(_clangcl NAMES clang-cl-19 clang-cl REQUIRED)
set(CMAKE_C_COMPILER   ${_clangcl})
set(CMAKE_CXX_COMPILER ${_clangcl})
find_program(CMAKE_LINKER NAMES lld-link-19 lld-link REQUIRED)
find_program(CMAKE_RC_COMPILER NAMES llvm-rc-19 llvm-rc REQUIRED)
find_program(CMAKE_MT NAMES llvm-mt-19 llvm-mt REQUIRED)
find_program(CMAKE_AR NAMES llvm-lib-19 llvm-lib REQUIRED)
set(CMAKE_C_COMPILER_TARGET   ${_target})
set(CMAKE_CXX_COMPILER_TARGET ${_target})

set(_inc "/imsvc ${XWIN_DIR}/crt/include /imsvc ${XWIN_DIR}/sdk/include/ucrt /imsvc ${XWIN_DIR}/sdk/include/um /imsvc ${XWIN_DIR}/sdk/include/shared")
# No fused multiply-add anywhere (CMakeLists.txt sets -ffp-contract=off only
# for non-MSVC compilers, and clang-cl counts as MSVC).
set(_fp "${_arch} /clang:-ffp-contract=off")
set(CMAKE_C_FLAGS_INIT   "--target=${_target} -fms-compatibility-version=19.40 ${_fp} ${_inc}")
set(CMAKE_CXX_FLAGS_INIT "--target=${_target} -fms-compatibility-version=19.40 ${_fp} ${_inc} /EHsc")
set(CMAKE_RC_FLAGS_INIT  "/I ${XWIN_DIR}/sdk/include/um /I ${XWIN_DIR}/sdk/include/shared /I ${XWIN_DIR}/crt/include /I ${XWIN_DIR}/sdk/include/ucrt")

set(_lib "/libpath:${XWIN_DIR}/crt/lib/${_libarch} /libpath:${XWIN_DIR}/sdk/lib/um/${_libarch} /libpath:${XWIN_DIR}/sdk/lib/ucrt/${_libarch}")
set(CMAKE_EXE_LINKER_FLAGS_INIT    "${_lib}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_lib}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${_lib}")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
# xwin has no debug CRT (msvcrtd.lib), so try_compile uses Release.
set(CMAKE_TRY_COMPILE_CONFIGURATION Release)
