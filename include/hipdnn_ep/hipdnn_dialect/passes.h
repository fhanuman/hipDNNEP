// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>

namespace mlir {
class Pass;
class OpPassManager;
}  // namespace mlir

namespace hipdnn_ep {

#define GEN_PASS_DECL
#include "hipdnn_ep/hipdnn_dialect/passes.h.inc"

}  // namespace hipdnn_ep
