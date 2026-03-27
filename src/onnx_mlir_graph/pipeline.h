// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>

#include "llvm/ADT/StringMap.h"

struct hipdnnHandle;
typedef hipdnnHandle* hipdnnHandle_t;

namespace mlir {
class OpPassManager;
}  // namespace mlir

namespace hipdnn_ep {

class HipDNNGraph;

/// Map of compiled hipDNN graphs, keyed by graph name.
using OnnxCompiledGraphMap =
    std::shared_ptr<llvm::StringMap<std::unique_ptr<HipDNNGraph>>>;

/// Build the ONNX-to-hipDNN pipeline:
///   ConvertOnnxToHipDNN -> EmptyTensorElimination -> OneShotBufferize
///     -> HipDNNFinalizeMemRefs
void buildOnnxToHipDNNPipeline(mlir::OpPassManager& pm, hipdnnHandle_t handle,
                               OnnxCompiledGraphMap output_graphs);

}  // namespace hipdnn_ep
