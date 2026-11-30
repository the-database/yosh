#!/bin/bash
# Xcode pre-build step: builds the yosh-ios static library for the platform Xcode is building
# (device or simulator) into target/<triple>/<profile>/libyosh_ios.a, which the app links.
set -euo pipefail
export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
cd "$(dirname "$0")/../../.."
case "${PLATFORM_NAME:-iphoneos}" in
  iphonesimulator) TRIPLE=aarch64-apple-ios-sim ;;
  *) TRIPLE=aarch64-apple-ios ;;
esac
PROFILE_FLAG=--release
[ "${CONFIGURATION:-Release}" = "Debug" ] && PROFILE_FLAG=
cargo build -p yosh-ios --target "$TRIPLE" $PROFILE_FLAG
