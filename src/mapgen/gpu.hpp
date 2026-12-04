// Optional GPU path of the learned generator (Vulkan compute, oml#19), a
// prototype: the sketch network (SketchNet::run) and the tile network's body
// (TileNet::features), int8 mode (quality fast and sketch) only.
//
// Built only with the CMake option OP2MAPLIB_GPU (defines OM_GPU). Vulkan is
// loaded at run time (libvulkan.so.1 / vulkan-1.dll), so the library has no
// link dependency on it; without a loader or a suitable device everything
// runs on the CPU as before.
//
// The GPU must give the same bits as the CPU (otherwise the same seed gives
// another map, see oml#19): the shaders keep the float steps of net.cpp in
// the same order (no FMA, fp32 denormals kept, exact division), the int8
// products are exact integers, and GroupNorm's statistics come from the CPU
// code itself, reading the GPU memory (or, OM_MAPGEN_GPU_STATS=gpu, from a
// shader with the same 8 double lanes - slow, a serial chain).
//
// Environment (prototype): OM_MAPGEN_GPU = 1 runs the sketch network on the
// GPU; = check runs it on both and reports differing values on stderr (the
// CPU result is used). OM_MAPGEN_GPU_DEVICE = n picks device n (e.g. the
// llvmpipe software device for a second implementation).
#pragma once

#include "net.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace om::nn::gpu {

/// 0 = CPU, 1 = GPU, 2 = check (GPU and CPU, compared; the CPU result is
/// used): from the pool (setting "device"), OM_MAPGEN_GPU = 0 / 1 / check
/// overrides it (measuring).
int mode(const Pool& pool);
/// Called on the first run of each network on the GPU, after comparing it
/// with the CPU: on a difference the GPU is not used again (start-up self test).
void verified(const char* what, bool same);
/// Drops the GPU copies of the weights (they are found by address; a model
/// loaded later could have the address of a freed one).
void dropWeights();
/// Runs the sketch network on the GPU. False (nothing written) when there is
/// no usable device or the size is not supported; the caller then uses the CPU.
bool sketchRun(const SketchNet& net, int h, int w, const int32_t* wall, const int32_t* ground, const int32_t* zone,
               Act& wallLogits, Act& groundLogits, Pool& pool);
/// The tile network's body (TileNet::features) on the GPU; false as above.
/// Small windows (below OM_MAPGEN_GPU_WAIT cells) from several threads run
/// together in batches, several windows per dispatch (see gpu.cpp).
bool tileFeatures(const TileNet& net, int h, int w, const int32_t* tiles, const Act& pos, const Act& sketch, Act& out,
                  Pool& pool);
/// Name of the device in use ("" without one or when it is switched off).
std::string deviceName();
/// Highest GPU memory held at once (bytes) since start.
size_t peakBytes();

}  // namespace om::nn::gpu
