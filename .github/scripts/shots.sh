#!/usr/bin/env bash
# Takes the design screenshots on the emulator: each screen on the Fold 7's inner screen and its cover screen.
# Uses the debug-only "shot" launch extra (see DebugShots.kt); release builds ignore it.
set -euo pipefail
PKG=dev.gpt2interp.next
APK=android/app/build/outputs/apk/debug/app-debug.apk
adb install -r "$APK"
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS 2>/dev/null || true
# The emulator's home screen app is slow on a software GPU and pops "isn't responding" over our screens.
# Turn it off (we launch our own screen directly), and let the system settle.
adb shell pm disable-user --user 0 com.google.android.apps.nexuslauncher >/dev/null 2>&1 || true
adb shell pm disable-user --user 0 com.android.launcher3 >/dev/null 2>&1 || true
sleep 20
mkdir -p shots
for disp in "inner 1968x2184 420" "cover 1080x2520 420"; do
  set -- $disp
  adb shell wm size "$2"; adb shell wm density "$3"
  for screen in welcome download chat play advanced; do
    adb shell pm clear $PKG >/dev/null
    adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot "$screen" >/dev/null
    sleep 7
    adb shell am broadcast -a android.intent.action.CLOSE_SYSTEM_DIALOGS >/dev/null 2>&1 || true
    sleep 1
    adb exec-out screencap -p > "shots/$1-$screen.png"
    echo "took $1-$screen ($(stat -c %s "shots/$1-$screen.png") bytes)"
  done
done
adb shell wm size reset; adb shell wm density reset
