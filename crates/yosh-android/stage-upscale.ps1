# Fill upscale/ (gitignored) for build-apk.ps1 / build-apk.sh: libaji's dispatcher and its
# backends for android-arm64, and a folder of models.
#
#   ./stage-upscale.ps1 -Aji <libaji build> -Models <models dir> [-Glob 2x_MangaJaNai_*]
#                       [-Qnn <aji_qnn build> -QnnRuntime <QNN runtime libs>] [-Vulkan]
#
# -Aji: an android-arm64 build of animejanai-inference (libaji.so, and libaji_vk.so for -Vulkan):
#   cmake -S <animejanai-inference> -B build-android -G Ninja -DCMAKE_BUILD_TYPE=Release `
#     -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a `
#     -DANDROID_PLATFORM=android-24 -DAJI_CUDA=OFF -DAJI_VULKAN=ON -DAJI_GLSLC=<glslc>
#   cmake --build build-android --target aji aji_vk
#   (the glslc must know GL_KHR_cooperative_matrix: the Vulkan SDK's, not the NDK r27c one)
# -Qnn: an aji_qnn build (libaji_qnn.so); -QnnRuntime: Qualcomm's QNN runtime for arm64-v8a
#   (libQnnHtp, libQnnSystem, libQnnHtpPrepare, the Stub / Skel pair of each HTP version).
#   The NPU is the backend on Snapdragon devices.
# -Vulkan: also bundle libaji_vk.so, the fallback elsewhere (slow on phone GPUs).
param(
    [Parameter(Mandatory)][string]$Aji,
    [Parameter(Mandatory)][string]$Models,
    [string]$Glob = "2x_MangaJaNai_*",
    [string]$Qnn,
    [string]$QnnRuntime,
    [switch]$Vulkan
)

$ErrorActionPreference = "Stop"
if (-not $Qnn -and -not $Vulkan) { throw "nothing to run the models: give -Qnn and -QnnRuntime, or -Vulkan" }
if ($Qnn -and -not $QnnRuntime) { throw "-Qnn needs -QnnRuntime" }
$NDK = "$env:LOCALAPPDATA\Android\Sdk\ndk\android-ndk-r27c"
$strip = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"

$dst = "$PSScriptRoot\upscale"
Remove-Item $dst -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$dst\lib", "$dst\assets\upscale-models" | Out-Null
$ours = @("$Aji\libaji.so")
if ($Vulkan) { $ours += "$Aji\libaji_vk.so" }
if ($Qnn) { $ours += "$Qnn\libaji_qnn.so" }
foreach ($lib in $ours) {
    $to = "$dst\lib\$(Split-Path $lib -Leaf)"
    Copy-Item $lib $to
    & $strip $to
}
if ($Qnn) {
    # Qualcomm's files as shipped (the Skel files are Hexagon code: never strip them)
    $qnnLibs = @("libQnnHtp.so", "libQnnSystem.so", "libQnnHtpPrepare.so") +
        @(Get-ChildItem $QnnRuntime -Filter "libQnnHtpV*.so" | ForEach-Object Name)
    foreach ($n in $qnnLibs) { Copy-Item "$QnnRuntime\$n" "$dst\lib\$n" }
}
$onnx = @(Get-ChildItem $Models -Filter "$Glob.onnx")
if (-not $onnx) { throw "no $Glob.onnx in $Models" }
$onnx | Copy-Item -Destination "$dst\assets\upscale-models"
$libMb = [math]::Round((Get-ChildItem "$dst\lib" | Measure-Object Length -Sum).Sum / 1MB)
$mb = [math]::Round(($onnx | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "Staged $(@(Get-ChildItem "$dst\lib").Count) libraries ($libMb MB) + $($onnx.Count) models ($mb MB) in $dst"
