#!/usr/bin/env bash
# Takes the design screenshots on the emulator: each screen on the Fold 7's inner screen and its cover screen.
# Uses the debug-only "shot" launch extra (see DebugShots.kt); release builds ignore it.
set -euo pipefail
PKG=dev.gpt2interp.next
APK=android/app/build/outputs/apk/debug/app-debug.apk
adb install -r "$APK"
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS 2>/dev/null || true
mkdir -p shots
for disp in "inner 1968x2184 420" "cover 1080x2520 420"; do
  set -- $disp
  adb shell wm size "$2"; adb shell wm density "$3"
  for screen in welcome download chat play advanced; do
    adb shell pm clear $PKG >/dev/null
    adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot "$screen" >/dev/null
    sleep 7
    adb exec-out screencap -p > "shots/$1-$screen.png"
    echo "took $1-$screen ($(stat -c %s "shots/$1-$screen.png") bytes)"
  done
done
adb shell wm size reset; adb shell wm density reset
