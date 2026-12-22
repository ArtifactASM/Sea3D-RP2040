// Sea3D-RP2040 - a low-level software 3D renderer for the RP2040 (dual Cortex-M0+, no FPU, no GPU).
//
// Explicit API in the spirit of Vulkan: you own the memory, declare pipelines (compiled per combination of
// framebuffer format / depth format / fragment shader / options), record command lists and submit them.
// The renderer only produces pixels; what happens to each finished band (USB, Wi-Fi, SPI display...) is
// up to the present callback.
//
// SPDX-License-Identifier: MIT
#pragma once

#define SEA3D_VERSION "0.1.0"

#include "s3d/config.h"
#include "s3d/math.h"
#include "s3d/types.h"
#include "s3d/pixel.h"
#include "s3d/raster.h"
#include "s3d/shaders.h"
#include "s3d/pipeline.h"
#include "s3d/device.h"
#include "s3d/link.h"
