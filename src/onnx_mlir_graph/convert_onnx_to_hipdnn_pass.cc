// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "pipeline.h"

#include "hipdnn_ep/hipdnn_dialect/HipDNNDialect.h"
#include "hipdnn_ep/hipdnn_graph/hipdnn_graph.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/Pass.h"

namespace hipdnn_ep {

namespace {

/// Build a temporary function containing a single ONNX op, compile it via
/// HipDNNGraph::BuildFromOnnxMLIR, and return the compiled graph.
/// The temp function is inserted into the module for valid MLIR structure,
/// then erased after compilation.
static std::unique_ptr<HipDNNGraph> compileOnnxOp(
    mlir::Operation* onnx_op, mlir::ModuleOp module, hipdnnHandle_t handle) {
  auto loc = onnx_op->getLoc();

  auto func_type = mlir::FunctionType::get(
      module.getContext(), onnx_op->getOperandTypes(),
      onnx_op->getResultTypes());

  // Insert a temporary func into the module body for valid IR structure.
  mlir::OpBuilder module_builder =
      mlir::OpBuilder::atBlockEnd(module.getBody());
  auto temp_func = mlir::func::FuncOp::create(
      module_builder, loc, "__hipdnn_compile_temp__", func_type);
  mlir::Block* entry = temp_func.addEntryBlock();

  mlir::OpBuilder body_builder(entry, entry->begin());
  mlir::IRMapping mapping;
  for (auto [operand, arg] :
       llvm::zip(onnx_op->getOperands(), entry->getArguments())) {
    mapping.map(operand, arg);
  }

  mlir::Operation* cloned = body_builder.clone(*onnx_op, mapping);
  mlir::func::ReturnOp::create(body_builder, loc, cloned->getResults());

  auto graph = std::make_unique<HipDNNGraph>(handle);
  Status status = graph->BuildFromOnnxMLIR(temp_func.getBody());
  if (status.failed()) {
    temp_func->erase();
    return nullptr;
  }

  status = graph->Compile();
  temp_func->erase();
  if (status.failed())
    return nullptr;

  return graph;
}

//===----------------------------------------------------------------------===//
// ConvertOnnxToHipDNNPass
//===----------------------------------------------------------------------===//

struct ConvertOnnxToHipDNNPass
    : public mlir::PassWrapper<ConvertOnnxToHipDNNPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertOnnxToHipDNNPass)

  ConvertOnnxToHipDNNPass(hipdnnHandle_t handle,
                          OnnxCompiledGraphMap output_graphs)
      : handle_(handle), output_graphs_(std::move(output_graphs)) {}

  llvm::StringRef getArgument() const override {
    return "convert-onnx-to-hipdnn";
  }

  llvm::StringRef getDescription() const override {
    return "Convert ONNX ops to hipdnn.execute via hipDNN graph compilation";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<hipdnn::HipDNNDialect>();
    registry.insert<mlir::func::FuncDialect>();
    registry.insert<mlir::tensor::TensorDialect>();
  }

  void runOnOperation() override;

 private:
  hipdnnHandle_t handle_;
  OnnxCompiledGraphMap output_graphs_;
  int graph_count_{0};
};

void ConvertOnnxToHipDNNPass::runOnOperation() {
  mlir::ModuleOp module = getOperation();

  for (auto func : module.getOps<mlir::func::FuncOp>()) {
    if (func.isDeclaration())
      continue;

    // Collect onnx.* ops first (can't modify while walking).
    llvm::SmallVector<mlir::Operation*> onnx_ops;
    func->walk([&](mlir::Operation* op) {
      llvm::StringRef op_name = op->getName().getStringRef();
      if (op_name.starts_with("onnx."))
        onnx_ops.push_back(op);
    });

    for (mlir::Operation* onnx_op : onnx_ops) {
      auto compiled = compileOnnxOp(onnx_op, module, handle_);
      if (!compiled) {
        onnx_op->emitError("failed to compile ONNX op via hipDNN");
        signalPassFailure();
        return;
      }

      std::string graph_name =
          "hipdnn_graph_" + std::to_string(graph_count_++);

      // Create replacement: tensor.empty for DPS outputs + hipdnn.execute.
      mlir::OpBuilder builder(onnx_op);
      auto loc = onnx_op->getLoc();

      llvm::SmallVector<mlir::Value> outs;
      for (auto result_type : onnx_op->getResultTypes()) {
        auto tensor_type = mlir::cast<mlir::RankedTensorType>(result_type);
        auto empty = mlir::tensor::EmptyOp::create(
            builder, loc, tensor_type.getShape(),
            tensor_type.getElementType());
        outs.push_back(empty);
      }

      llvm::SmallVector<mlir::Value> inputs(onnx_op->getOperands());
      auto exec_op = hipdnn::ExecuteOp::create(
          builder, loc, onnx_op->getResultTypes(),
          builder.getStringAttr(graph_name), inputs, outs);

      onnx_op->replaceAllUsesWith(exec_op->getResults());
      onnx_op->erase();

      if (output_graphs_) {
        (*output_graphs_)[graph_name] = std::move(compiled);
      }
    }
  }
}

}  // namespace

std::unique_ptr<mlir::Pass> createConvertOnnxToHipDNNPass(
    hipdnnHandle_t handle, OnnxCompiledGraphMap output_graphs) {
  return std::make_unique<ConvertOnnxToHipDNNPass>(handle,
                                                   std::move(output_graphs));
}

}  // namespace hipdnn_ep
