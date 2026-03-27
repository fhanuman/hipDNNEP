// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "pipeline.h"

#include "hipdnn_ep/hipdnn_dialect/passes.h"

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"

namespace hipdnn_ep {

// Declared in convert_onnx_to_hipdnn_pass.cc (no tablegen).
std::unique_ptr<mlir::Pass> createConvertOnnxToHipDNNPass(
    hipdnnHandle_t handle, OnnxCompiledGraphMap output_graphs);

void buildOnnxToHipDNNPipeline(mlir::OpPassManager& pm, hipdnnHandle_t handle,
                               OnnxCompiledGraphMap output_graphs) {
  // Step 1: Convert onnx.* ops to hipdnn.execute (compile hipDNN graphs)
  pm.addPass(createConvertOnnxToHipDNNPass(handle, std::move(output_graphs)));

  // Step 2: Fold tensor.empty into DPS destinations where possible
  pm.addPass(mlir::bufferization::createEmptyTensorEliminationPass());

  // Step 3: One-shot bufferize -- convert tensor program to memref program
  mlir::bufferization::OneShotBufferizePassOptions buf_opts;
  buf_opts.bufferizeFunctionBoundaries = true;
  buf_opts.functionBoundaryTypeConversion =
      mlir::bufferization::LayoutMapOption::IdentityLayoutMap;
  pm.addPass(mlir::bufferization::createOneShotBufferizePass(buf_opts));

  // Step 4: Promote returned memref allocs to function arguments
  pm.addPass(createHipDNNFinalizeMemRefsPass());
}

}  // namespace hipdnn_ep
