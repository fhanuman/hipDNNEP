// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "hipdnn_ep/hipdnn_graph/hipdnn_graph.h"

#include <memory>
#include <string>

namespace hipdnn_ep {

struct OnnxIRBuilderImpl;

/// OnnxIRBuilder converts ORT subgraphs to MLIR modules using standard
/// tensor types and generic ONNX operations (no torch-mlir dependency).
///
/// Example generated IR:
///   func.func @main(%arg0: tensor<1x3x32x32xf32>,
///                   %arg1: tensor<16x3x3x3xf32>)
///       -> tensor<1x16x30x30xf32> {
///     %0 = "onnx.Conv"(%arg0, %arg1) {strides = [1, 1], ...}
///         : (tensor<1x3x32x32xf32>, tensor<16x3x3x3xf32>)
///           -> tensor<1x16x30x30xf32>
///     return %0 : tensor<1x16x30x30xf32>
///   }
class OnnxIRBuilder {
 public:
  OnnxIRBuilder();
  ~OnnxIRBuilder();

  OnnxIRBuilder(const OnnxIRBuilder&) = delete;
  OnnxIRBuilder& operator=(const OnnxIRBuilder&) = delete;

  /// Build an MLIR module from ORT graph components.
  /// Uses standard RankedTensorType and generic onnx.* operations.
  bool BuildModule(const std::vector<Ort::ConstValueInfo>& inputs,
                   const std::vector<Ort::ConstValueInfo>& outputs,
                   const std::vector<Ort::ConstNode>& nodes);

  /// Print the built module to a string.
  std::string PrintModule() const;

  /// Run the ONNX-to-hipDNN pipeline on the built module.
  /// Converts onnx.* ops to hipdnn.execute, bufferizes, and finalizes memrefs.
  /// When dump_ir_after_all is true, prints IR to stderr after every pass.
  /// When dump_ir_file is non-empty, writes all per-pass IR to that file.
  bool RunPipeline(hipdnnHandle_t handle, bool dump_ir_after_all = false,
                   const std::string& dump_ir_file = "");

  /// Get a compiled graph by name from the cache.
  HipDNNGraph* GetCompiledGraph(const std::string& name);

  /// Get the number of compiled graphs in the cache.
  size_t GetCompiledGraphCount() const;

 private:
  std::unique_ptr<OnnxIRBuilderImpl> impl_;
};

}  // namespace hipdnn_ep
