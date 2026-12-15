#!/usr/bin/env bash
# Takes the design screenshots on the emulator: each screen on the Fold 7's inner screen and its cover screen.
# Uses the debug-only "shot" launch extra (see DebugShots.kt); release builds ignore it.
set -euo pipefail
PKG=${PKG:-dev.gpt2interp.next}
APK=android/app/build/outputs/apk/debug/app-debug.apk
adb install -r "$APK"
adb shell pm grant $PKG android.permission.POST_NOTIFICATIONS 2>/dev/null || true
# The emulator's home screen app is slow on a software GPU and pops "isn't responding" over our screens.
# Turn it off (we launch our own screen directly), and let the system settle.
adb shell pm disable-user --user 0 com.google.android.apps.nexuslauncher >/dev/null 2>&1 || true
adb shell pm disable-user --user 0 com.android.launcher3 >/dev/null 2>&1 || true
# "System isn't responding" pop-ups come from the emulator's own slowness on a software GPU, not the app; hide them
# (a test-only setting) so they don't cover the screenshots.
adb shell settings put global hide_error_dialogs 1 || true
sleep 20
mkdir -p shots
REAL=${REAL_MODEL:-Qwen/Qwen3.5-0.8B}
# Models go to the shared FoldLab folder, so the one download survives "pm clear" between screens.
adb shell appops set --uid $PKG MANAGE_EXTERNAL_STORAGE allow 2>/dev/null || adb shell appops set $PKG MANAGE_EXTERNAL_STORAGE allow || true

# Waits for the app to log "READY <name>" (debug builds only), then captures the screen.
wait_ready() {
  for i in $(seq 1 "$2"); do
    if adb logcat -d -s FoldShots:I | grep -q "READY $1"; then return 0; fi
    if adb logcat -d -s FoldShots:I | grep -q "READY error"; then adb logcat -d -s FoldShots:I | tail -3; return 1; fi
    sleep 1
  done
  echo "timed out waiting for $1"; return 1
}

for disp in "inner 1968x2184 420" "cover 1080x2520 420"; do
  set -- $disp
  adb shell wm size "$2"; adb shell wm density "$3"
  # 1. A real model, a real question: the web, the word inspector and a layer, from the engine's own numbers.
  adb shell pm clear $PKG >/dev/null
  adb shell appops set --uid $PKG MANAGE_EXTERNAL_STORAGE allow 2>/dev/null || adb shell appops set $PKG MANAGE_EXTERNAL_STORAGE allow || true
  adb logcat -c
  adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot live --es real "$REAL" >/dev/null
  for stage in home thinking live word layer web heads knockweb steerweb; do
    ok=0; wait_ready "$stage" 900 && ok=1
    if [ $ok = 0 ] && [ "$stage" = home ]; then
      # A cold emulator can freeze the first launch for good; try once more from scratch.
      echo "home never came; launching again"; adb shell am force-stop $PKG; adb logcat -c
      adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot live --es real "$REAL" >/dev/null
      wait_ready "$stage" 900 && ok=1
    fi
    if [ $ok = 1 ]; then
      adb shell am broadcast -a android.intent.action.CLOSE_SYSTEM_DIALOGS >/dev/null 2>&1 || true
      adb exec-out screencap -p > "shots/$1-real-$stage.png"; echo "took $1-real-$stage"
      # A short screen recording of the hands-on web (flying into a layer, heads, knock-outs), inner screen only.
      if [ "$stage" = web ] && [ "$1" = inner ]; then
        (adb shell screenrecord --time-limit 40 --bit-rate 4000000 --size 984x1092 /sdcard/web.mp4 || true) &
        REC=$!
      fi
    else break; fi
  done
  if [ -n "${REC:-}" ]; then wait "$REC" || true; sleep 2; adb pull /sdcard/web.mp4 shots/inner-web.mp4 || true; REC=; fi
  adb logcat -d | grep -E "FoldShots" | tail -12 || true
  adb logcat -d -b crash | head -60 || true
  adb logcat -d | grep -A12 "ANR in" | head -40 || true
  # 1b. Inner screen only: Replay on a real answer, then the Playground run end to end on real models
  # (the guessing game, GPT-2 vs Qwen, a named feature, the true/false demo, a share card).
  if [ "$1" = inner ]; then
    adb shell pm clear $PKG >/dev/null
    adb shell appops set --uid $PKG MANAGE_EXTERNAL_STORAGE allow 2>/dev/null || true
    adb logcat -c
    adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot replay --es real "$REAL" >/dev/null
    if wait_ready replay 900; then adb exec-out screencap -p > "shots/$1-real-replay.png"; echo "took $1-real-replay"; fi
    adb shell pm clear $PKG >/dev/null
    adb shell appops set --uid $PKG MANAGE_EXTERNAL_STORAGE allow 2>/dev/null || true
    adb logcat -c
    adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot ideas --es real "$REAL" >/dev/null
    for stage in guess guess-result side features lie share; do
      # The first stage waits for GPT-2 (about 550 MB) to download and load next to Qwen.
      if wait_ready "$stage" 1800; then
        adb shell am broadcast -a android.intent.action.CLOSE_SYSTEM_DIALOGS >/dev/null 2>&1 || true
        adb exec-out screencap -p > "shots/$1-real-$stage.png"; echo "took $1-real-$stage"
      else break; fi
    done
    wait_ready done 600 || true
    echo "--- Playground results (from the models themselves)"
    adb logcat -d -s FoldShots:I | grep "RESULT" || true
    adb logcat -d -b crash | head -60 || true
  fi
  # 2. The other screens (agent mode's screens show labeled sample data; nothing is sent).
  for screen in welcome download play duel duel-inside models imagine knock voice remote agent agent-reports agent-setup ideas guess lie; do
    adb shell pm clear $PKG >/dev/null
    adb shell appops set --uid $PKG MANAGE_EXTERNAL_STORAGE allow 2>/dev/null || true
    adb shell am start -W -n $PKG/dev.gpt2interp.MainActivity --es shot "$screen" >/dev/null
    sleep 8; case "$screen" in duel*) sleep 20;; esac
    adb shell am broadcast -a android.intent.action.CLOSE_SYSTEM_DIALOGS >/dev/null 2>&1 || true
    sleep 1
    adb exec-out screencap -p > "shots/$1-$screen.png"
    echo "took $1-$screen ($(stat -c %s "shots/$1-$screen.png") bytes)"
  done
done
adb shell wm size reset; adb shell wm density reset
