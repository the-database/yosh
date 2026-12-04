# Fill upscale/ (gitignored) for build-apk.ps1 / build-apk.sh from an android-arm64 build of
# libaji and a folder of models:
#   cmake -S <animejanai-inference> -B build-android -G Ninja -DCMAKE_BUILD_TYPE=Release `
#     -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a `
#     -DANDROID_PLATFORM=android-24 -DAJI_CUDA=OFF -DAJI_VULKAN=ON -DAJI_GLSLC=<glslc>
#   cmake --build build-android --target aji aji_vk
#   ./stage-upscale.ps1 <build-android> <models dir> [model glob, default 2x_MangaJaNai_*]
# (The glslc must know GL_KHR_cooperative_matrix: the Vulkan SDK's, not the NDK r27c one.)
param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Models,
    [string]$Glob = "2x_MangaJaNai_*"
)

$ErrorActionPreference = "Stop"
$NDK = "$env:LOCALAPPDATA\Android\Sdk\ndk\android-ndk-r27c"
$strip = "$NDK\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"

$dst = "$PSScriptRoot\upscale"
Remove-Item $dst -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$dst\lib", "$dst\assets\upscale-models" | Out-Null
foreach ($lib in "libaji.so", "libaji_vk.so") {
    Copy-Item "$Build\$lib" "$dst\lib\$lib"
    & $strip "$dst\lib\$lib"
}
$onnx = @(Get-ChildItem $Models -Filter "$Glob.onnx")
if (-not $onnx) { throw "no $Glob.onnx in $Models" }
$onnx | Copy-Item -Destination "$dst\assets\upscale-models"
$mb = [math]::Round(($onnx | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "Staged libaji + $($onnx.Count) models ($mb MB) in $dst"
