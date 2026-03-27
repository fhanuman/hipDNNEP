// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "hipdnn_ep/onnx_mlir_graph/ir_builder.h"
#include "hipdnn_ep/utils/ep_utils.h"

#ifdef HIPDNN_EP_HAS_ONNX_GRAPH

#include "onnx_stub_dialect.h"
#include "pipeline.h"

#include "hipdnn_ep/hipdnn_dialect/BufferizableOpInterfaceImpl.h"
#include "hipdnn_ep/hipdnn_dialect/HipDNNDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

namespace hipdnn_ep {

namespace {

static mlir::FailureOr<mlir::Type> ConvertElementType(
    mlir::MLIRContext* ctx, ONNXTensorElementDataType dtype) {
  switch (dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return mlir::Float32Type::get(ctx);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return mlir::Float16Type::get(ctx);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return mlir::IntegerType::get(ctx, 64);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return mlir::IntegerType::get(ctx, 32);
    default:
      return mlir::failure();
  }
}

static mlir::FailureOr<mlir::Type> ConvertTensorType(
    mlir::MLIRContext* ctx, ONNXTensorElementDataType dtype,
    const std::vector<int64_t>& shape) {
  auto elem = ConvertElementType(ctx, dtype);
  if (mlir::failed(elem))
    return mlir::failure();
  return mlir::RankedTensorType::get(shape, *elem);
}

static mlir::FailureOr<mlir::Attribute> ConvertAttribute(
    mlir::MLIRContext* ctx, Ort::ConstOpAttr attr) {
  switch (attr.GetType()) {
    case ORT_OP_ATTR_INT: {
      int64_t value;
      if (!attr.GetValue(value).IsOK())
        return mlir::failure();
      return mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 64), value);
    }
    case ORT_OP_ATTR_FLOAT: {
      float value;
      if (!attr.GetValue(value).IsOK())
        return mlir::failure();
      return mlir::FloatAttr::get(mlir::Float32Type::get(ctx), value);
    }
    case ORT_OP_ATTR_STRING: {
      std::string value;
      if (!attr.GetValue(value).IsOK())
        return mlir::failure();
      return mlir::StringAttr::get(ctx, value);
    }
    case ORT_OP_ATTR_INTS: {
      std::vector<int64_t> values;
      if (!attr.GetValueArray(values).IsOK())
        return mlir::failure();
      llvm::SmallVector<mlir::Attribute> elements;
      auto int_type = mlir::IntegerType::get(ctx, 64);
      for (int64_t v : values)
        elements.push_back(mlir::IntegerAttr::get(int_type, v));
      return mlir::ArrayAttr::get(ctx, elements);
    }
    case ORT_OP_ATTR_FLOATS: {
      std::vector<float> values;
      if (!attr.GetValueArray(values).IsOK())
        return mlir::failure();
      llvm::SmallVector<mlir::Attribute> elements;
      auto float_type = mlir::Float32Type::get(ctx);
      for (float v : values)
        elements.push_back(mlir::FloatAttr::get(float_type, v));
      return mlir::ArrayAttr::get(ctx, elements);
    }
    default:
      return mlir::failure();
  }
}

static void loadOnnxDialects(mlir::MLIRContext& ctx) {
  mlir::DialectRegistry registry;
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  hipdnn::registerBufferizableOpInterfaceExternalModels(registry);
  ctx.appendDialectRegistry(registry);

  ctx.loadDialect<OnnxStubDialect>();
  ctx.loadDialect<mlir::func::FuncDialect>();
  ctx.loadDialect<mlir::tensor::TensorDialect>();
  ctx.loadDialect<mlir::arith::ArithDialect>();
  ctx.loadDialect<hipdnn::HipDNNDialect>();
  ctx.loadDialect<mlir::bufferization::BufferizationDialect>();
  ctx.loadDialect<mlir::memref::MemRefDialect>();
}

}  // namespace

struct OnnxIRBuilderImpl {
  mlir::MLIRContext ctx;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  llvm::StringMap<std::unique_ptr<HipDNNGraph>> compiled_graphs;

  OnnxIRBuilderImpl() { loadOnnxDialects(ctx); }

  bool BuildModule(const std::vector<Ort::ConstValueInfo>& inputs,
                   const std::vector<Ort::ConstValueInfo>& outputs,
                   const std::vector<Ort::ConstNode>& nodes);

  std::string PrintModule() const;

  bool RunPipeline(hipdnnHandle_t handle, bool dump_ir_after_all,
                   const std::string& dump_ir_file);

  HipDNNGraph* GetCompiledGraph(const std::string& name);

  size_t GetCompiledGraphCount() const { return compiled_graphs.size(); }
};

bool OnnxIRBuilderImpl::BuildModule(
    const std::vector<Ort::ConstValueInfo>& inputs,
    const std::vector<Ort::ConstValueInfo>& outputs,
    const std::vector<Ort::ConstNode>& nodes) {
  module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  mlir::OpBuilder builder(module->getBodyRegion());

  llvm::SmallVector<mlir::Type> arg_types;
  llvm::StringMap<mlir::Value> value_map;

  for (const auto& input : inputs) {
    auto shape = GetTensorShape(input);
    if (!shape.has_value())
      return false;
    auto type = ConvertTensorType(&ctx, GetTensorElementType(input), *shape);
    if (mlir::failed(type))
      return false;
    arg_types.push_back(*type);
  }

  llvm::SmallVector<mlir::Type> result_types;
  for (const auto& output : outputs) {
    auto shape = GetTensorShape(output);
    if (!shape.has_value())
      return false;
    auto type = ConvertTensorType(&ctx, GetTensorElementType(output), *shape);
    if (mlir::failed(type))
      return false;
    result_types.push_back(*type);
  }

  auto func_type = mlir::FunctionType::get(&ctx, arg_types, result_types);
  auto func = mlir::func::FuncOp::create(
      builder, mlir::UnknownLoc::get(&ctx), "main", func_type);

  mlir::Block* entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  for (size_t i = 0; i < inputs.size(); ++i) {
    value_map[inputs[i].GetName()] = entry->getArgument(i);
  }

  for (const auto& node : nodes) {
    llvm::SmallVector<mlir::Value> input_values;
    for (const auto& input : node.GetInputs()) {
      auto it = value_map.find(input.GetName());
      if (it == value_map.end()) {
        mlir::emitError(mlir::UnknownLoc::get(&ctx))
            << "input value not found: " << input.GetName();
        return false;
      }
      input_values.push_back(it->second);
    }

    auto output_infos = node.GetOutputs();
    llvm::SmallVector<mlir::Type> node_result_types;
    for (const auto& out : output_infos) {
      auto shape = GetTensorShape(out);
      if (!shape.has_value())
        return false;
      auto type = ConvertTensorType(&ctx, GetTensorElementType(out), *shape);
      if (mlir::failed(type))
        return false;
      node_result_types.push_back(*type);
    }

    // Build a generic ONNX operation using OperationState
    auto loc = mlir::UnknownLoc::get(&ctx);
    std::string op_name = "onnx." + node.GetOperatorType();

    mlir::OperationState state(loc, op_name);
    state.addOperands(input_values);
    state.addTypes(node_result_types);

    mlir::Operation* op = builder.create(state);

    for (const auto& attr : node.GetAttributes()) {
      auto mlir_attr = ConvertAttribute(&ctx, attr);
      if (mlir::failed(mlir_attr))
        return false;
      op->setAttr(attr.GetName(), *mlir_attr);
    }

    for (size_t i = 0; i < op->getNumResults() && i < output_infos.size();
         ++i) {
      value_map[output_infos[i].GetName()] = op->getResult(i);
    }
  }

  llvm::SmallVector<mlir::Value> return_values;
  for (const auto& output : outputs) {
    auto it = value_map.find(output.GetName());
    if (it == value_map.end()) {
      mlir::emitError(mlir::UnknownLoc::get(&ctx))
          << "output value not found: " << output.GetName();
      return false;
    }
    return_values.push_back(it->second);
  }

  mlir::func::ReturnOp::create(builder, mlir::UnknownLoc::get(&ctx),
                               return_values);
  return true;
}

std::string OnnxIRBuilderImpl::PrintModule() const {
  if (!module)
    return "";
  std::string result;
  llvm::raw_string_ostream os(result);
  module.get().print(os);
  return result;
}

bool OnnxIRBuilderImpl::RunPipeline(hipdnnHandle_t handle,
                                    bool dump_ir_after_all,
                                    const std::string& dump_ir_file) {
  if (!module)
    return false;

  auto output_graphs =
      std::make_shared<llvm::StringMap<std::unique_ptr<HipDNNGraph>>>();

  mlir::PassManager pm(module->getContext());

  std::unique_ptr<llvm::raw_fd_ostream> file_stream;
  if (!dump_ir_file.empty()) {
    std::error_code ec;
    file_stream = std::make_unique<llvm::raw_fd_ostream>(
        dump_ir_file, ec, llvm::sys::fs::OF_Text);
    if (ec) {
      llvm::errs() << "Warning: failed to open IR dump file '" << dump_ir_file
                    << "': " << ec.message() << ". Falling back to stderr.\n";
      file_stream.reset();
    }
  }

  if (file_stream) {
    pm.getContext()->disableMultithreading();
    pm.enableIRPrinting(
        [](mlir::Pass*, mlir::Operation*) { return true; },
        [](mlir::Pass*, mlir::Operation*) { return true; },
        /*printModuleScope=*/true, /*printAfterOnlyOnChange=*/true,
        /*printAfterOnlyOnFailure=*/false, *file_stream);
  } else if (dump_ir_after_all || !dump_ir_file.empty()) {
    pm.getContext()->disableMultithreading();
    pm.enableIRPrinting();
  }

  buildOnnxToHipDNNPipeline(pm, handle, output_graphs);

  if (mlir::failed(pm.run(*module)))
    return false;

  for (auto& entry : *output_graphs) {
    compiled_graphs[entry.first()] = std::move(entry.second);
  }

  return true;
}

HipDNNGraph* OnnxIRBuilderImpl::GetCompiledGraph(const std::string& name) {
  auto it = compiled_graphs.find(name);
  return it == compiled_graphs.end() ? nullptr : it->second.get();
}

//
// OnnxIRBuilder - public interface delegates to Impl
//

OnnxIRBuilder::OnnxIRBuilder()
    : impl_(std::make_unique<OnnxIRBuilderImpl>()) {}

OnnxIRBuilder::~OnnxIRBuilder() = default;

bool OnnxIRBuilder::BuildModule(
    const std::vector<Ort::ConstValueInfo>& inputs,
    const std::vector<Ort::ConstValueInfo>& outputs,
    const std::vector<Ort::ConstNode>& nodes) {
  return impl_->BuildModule(inputs, outputs, nodes);
}

std::string OnnxIRBuilder::PrintModule() const {
  return impl_->PrintModule();
}

bool OnnxIRBuilder::RunPipeline(hipdnnHandle_t handle,
                                bool dump_ir_after_all,
                                const std::string& dump_ir_file) {
  return impl_->RunPipeline(handle, dump_ir_after_all, dump_ir_file);
}

HipDNNGraph* OnnxIRBuilder::GetCompiledGraph(const std::string& name) {
  return impl_->GetCompiledGraph(name);
}

size_t OnnxIRBuilder::GetCompiledGraphCount() const {
  return impl_->GetCompiledGraphCount();
}

}  // namespace hipdnn_ep

#else  // !HIPDNN_EP_HAS_ONNX_GRAPH

namespace hipdnn_ep {

struct OnnxIRBuilderImpl {};

OnnxIRBuilder::OnnxIRBuilder() = default;
OnnxIRBuilder::~OnnxIRBuilder() = default;

bool OnnxIRBuilder::BuildModule(
    const std::vector<Ort::ConstValueInfo>& /*inputs*/,
    const std::vector<Ort::ConstValueInfo>& /*outputs*/,
    const std::vector<Ort::ConstNode>& /*nodes*/) {
  return false;
}

std::string OnnxIRBuilder::PrintModule() const { return ""; }

bool OnnxIRBuilder::RunPipeline(hipdnnHandle_t /*handle*/,
                                bool /*dump_ir_after_all*/,
                                const std::string& /*dump_ir_file*/) {
  return false;
}

HipDNNGraph* OnnxIRBuilder::GetCompiledGraph(const std::string& /*name*/) {
  return nullptr;
}

size_t OnnxIRBuilder::GetCompiledGraphCount() const { return 0; }

}  // namespace hipdnn_ep

#endif  // HIPDNN_EP_HAS_ONNX_GRAPH
