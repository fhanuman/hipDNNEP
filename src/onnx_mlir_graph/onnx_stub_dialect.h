// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "mlir/IR/Dialect.h"

namespace hipdnn_ep {

/// Minimal dialect that claims the "onnx" namespace and allows unknown
/// operations.  This lets MLIR parse/create ops like "onnx.Conv" without
/// requiring the full onnx-mlir dialect definitions.
class OnnxStubDialect : public mlir::Dialect {
 public:
  explicit OnnxStubDialect(mlir::MLIRContext* ctx)
      : Dialect(getDialectNamespace(), ctx,
                mlir::TypeID::get<OnnxStubDialect>()) {
    allowUnknownOperations();
  }
  static constexpr llvm::StringLiteral getDialectNamespace() { return "onnx"; }
};

}  // namespace hipdnn_ep
