# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

# Static library for ONNX-MLIR graph (stub when ONNX_GRAPH not available)
set(LIB_NAME hipdnn_ep_src_onnx_mlir_graph)
set(ONNX_MLIR_GRAPH_SOURCES ir_builder.cc)

if(HIPDNN_EP_ENABLE_ONNX_GRAPH)
  list(APPEND ONNX_MLIR_GRAPH_SOURCES
    convert_onnx_to_hipdnn_pass.cc
    pipeline.cc
  )
endif()

add_library(${LIB_NAME} STATIC ${ONNX_MLIR_GRAPH_SOURCES})
add_library(hipdnn_ep::src::onnx_mlir_graph ALIAS ${LIB_NAME})

target_link_libraries(${LIB_NAME} PUBLIC hipdnn_ep::src::utils)

if(NOT HIPDNN_EP_ENABLE_ONNX_GRAPH)
  return()
endif()

target_include_directories(${LIB_NAME} PUBLIC
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/include
  # Local headers: onnx_stub_dialect.h, pipeline.h
  ${CMAKE_CURRENT_SOURCE_DIR}
)

# MLIR requires no RTTI; hipDNN frontend headers require RTTI.
# Platform-aware RTTI flags.
if(MSVC)
  target_compile_options(${LIB_NAME} PRIVATE /GR-)
else()
  target_compile_options(${LIB_NAME} PRIVATE -fno-rtti)
endif()

target_compile_definitions(${LIB_NAME} PUBLIC HIPDNN_EP_HAS_ONNX_GRAPH)

target_link_libraries(${LIB_NAME} PUBLIC
  hipdnn_ep::src::hipdnn_graph
  hipdnn_ep::src::hipdnn_dialect
  MLIRArithTransforms
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTransforms
  MLIRPass
  MLIRIR
  LLVMSupport
)

add_dependencies(${LIB_NAME} HipDNNDialectIncGen HipDNNSharedPassIncGen)
