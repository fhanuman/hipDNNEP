# Run the OnnxGraphBasicConv2D test (build + execute).
# Usage:
#   .\scripts\run_onnx_graph_test.ps1            # build & run
#   .\scripts\run_onnx_graph_test.ps1 -DumpIR    # build & run with MLIR IR dumps
#   .\scripts\run_onnx_graph_test.ps1 -NoBuild   # skip build, just run

param(
    [switch]$DumpIR,
    [switch]$NoBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Preset = "Win-RelWithDebInfo-OnnxGraph"
$SourceDir = Join-Path $RepoRoot "hipDNNEP"
$BuildDir = Join-Path $RepoRoot "build\hipDNNEP\$Preset"
$TestDir = Join-Path $BuildDir "test"
$TestFilter = "HipDNNConvTest.OnnxGraphBasicConv2D"

if (-not $NoBuild) {
    Write-Host "`n=== Building ($Preset) ===" -ForegroundColor Cyan
    cmake --build --preset $Preset --config RelWithDebInfo 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Build failed." -ForegroundColor Red
        exit 1
    }
    Write-Host "Build succeeded." -ForegroundColor Green
}

if ($DumpIR) {
    $env:HIPDNN_TEST_DUMP_IR = "1"
    Write-Host "`n=== IR dumping enabled ===" -ForegroundColor Yellow
}

Write-Host "`n=== Running $TestFilter ===" -ForegroundColor Cyan
Push-Location $TestDir
try {
    & .\hipdnn_ep_tests.exe --gtest_filter=$TestFilter
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nTest FAILED." -ForegroundColor Red
        exit 1
    }
    Write-Host "`nTest PASSED." -ForegroundColor Green
} finally {
    Pop-Location
    if ($DumpIR) {
        Remove-Item Env:\HIPDNN_TEST_DUMP_IR -ErrorAction SilentlyContinue
    }
}
