# Fold Lab v8: use the Fold's AI from an iPhone

The Fold runs the model. Any iPhone (or any phone or laptop) opens a link in Safari and chats with it, with the glass box (each word lit by how sure the model was, tap a word to see the near misses, a live speed and memory panel) and the interpretability lab (attention, focus, patching, induction). Nothing goes to a cloud.

## 1. Get the APK

1. Open the latest "Build Fold APK" run on the `claude/foldlink` branch: https://github.com/LimenArc/Claude/actions/workflows/foldlink-apk.yml
2. Download the artifact `FoldLab-v8-apk` (sign in to GitHub first). It's a zip; inside is `FoldLab-v8.apk`.
3. Copy it to the Fold, tap it, and allow "Install unknown apps" for your file app if it asks.

**Update or fresh install?** The run's summary says which key signed it.
- If it says "Signing with the app's own key", it installs straight over v7 and keeps your model and settings.
- If it shows the warning "signing with the debug key", Android will refuse to install it over v7. Uninstall v7 first. This deletes v7's downloaded model and settings, so you'll load the model again.

To make every build install as an update, add two repository secrets once (GitHub → Settings → Secrets and variables → Actions):
- `FOLD_KEYSTORE_B64`: the app's keystore file, base64-encoded (`base64 -w0 gpt2interp.jks`).
- `FOLD_KEYSTORE_PASSWORD`: its password.

The keystore is never stored in this repository.

## 2. Share to an iPhone

1. On the Fold: **Advanced → Share to iPhone → Start sharing**. Allow notifications so Android keeps the server alive while the screen is off.
2. Put both phones on the same network. The easiest is the Fold's own hotspot: turn it on, then join it from the iPhone. Home Wi-Fi works too. Some guest and hotel Wi-Fi blocks phones from seeing each other, so use the hotspot there.
3. On the iPhone, point the Camera at the QR code. Safari opens the page and the 6-digit code fills itself in. Or type the link shown (for example `http://192.168.x.x:8080/`) and enter the code.
4. Optional: in Safari tap **Share → Add to Home Screen** for an app icon.

Several people can connect at once. They take turns on the model, and the page shows when the Fold is busy and how many are waiting. **New code** signs everyone out. Wrong codes lock that phone out for a minute, longer if it keeps guessing, and after 40 wrong tries in total the code changes itself.

## 3. From farther away (optional)

**Tailscale (recommended).** Install Tailscale on the Fold and the iPhone and sign in to the same account. The Share screen then lists a Tailscale address that works from anywhere, privately, without opening anything to the internet. This works with "Allow people over the internet" left **off**.

**A public tunnel (only if you need strangers to reach it).** A tunnel app (for example Cloudflare Tunnel or ngrok) gives the Fold a public web address. The app refuses tunnel visitors until you turn on **Allow people over the internet**, and that switch is off every time sharing starts.

The risks if you turn it on:
- Anyone who gets the link can try codes. The lockout slows guessers and the code changes after many wrong tries, but the link is now findable.
- The Fold works for whoever is in: battery, heat and data on your phone.
- Inside the tunnel the server speaks plain HTTP. The tunnel adds HTTPS on the public side, but trust the tunnel provider accordingly.
- Turn the switch off (or stop sharing) when you're done.

## What's tested and what isn't

- The phone server and the iPhone page were tested end to end against a fake engine: login, lockout, internet gate, chat streaming with the glass-box data, every lab route, body limits and the queue (12 server tests and 26 page checks).
- The Android app compiles in GitHub Actions, and the server tests run there on every push.
- Not yet seen: the real app on a Fold and the page rendered in real Safari. Report anything that looks off.
