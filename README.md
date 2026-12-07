# Earth AI Sim — Android APK Project

Native Android WebView project wrapping the **3D Earth Environment & Machine Brain RL Simulation** (`com.earthai.sim`).

## Project Highlights
- Uses `androidx.webkit.WebViewAssetLoader` (`https://appassets.androidplatform.net/assets/www/index.html`) so ES modules, Three.js, WebGL, and `localStorage` brain saves work cleanly inside Android WebView.
- Hardware-accelerated `WebView` with adaptive vector launcher icon (`Earth AI Sim`).
- Automated GitHub Actions workflow (`.github/workflows/build-apk.yml`) that bundles `three@0.170.0` into `assets/www/vendor/` so the built APK runs **100% offline**, then compiles `app-debug.apk`.
- Three.js is also committed under `app/src/main/assets/www/vendor/` (import map in `index.html` points to `./vendor/...`), so the web version and the APK both work offline with no CDN dependency.

## Run the Web Version (Browser)

The simulation itself lives in `app/src/main/assets/www/` (`index.html` + `js/` + `style.css` + `vendor/`). Serve that folder with any static server, e.g.:

```bash
cd app/src/main/assets/www
python3 -m http.server 8000
# open http://localhost:8000
```

> Note: ES modules + import maps require serving over HTTP (not `file://`). All dependencies are vendored locally — no internet needed.

## How to Get the `.apk` (2 Options)

### Option 1: GitHub Actions (No PC / Android Studio Needed)
1. Push this repository to GitHub.
2. Open the **Actions** tab and run **Build Android APK** (or let it trigger automatically on push).
3. Download **`Earth-AI-Sim-debug-apk`** from the workflow run artifacts, unzip it, and install `app-debug.apk` on your Android phone.

### Option 2: Android Studio (PC)
1. Open this folder in Android Studio.
2. If the Gradle wrapper is missing, run `gradle wrapper --gradle-version 8.10.2` once (CI uses `gradle/actions/setup-gradle` and needs no wrapper).
3. Let Gradle sync, then click **Build → Build Bundle(s) / APK(s) → Build APK(s)**.

## Notes
- `three@0.170.0` ships only `three.module.js` (no `three.core.js`). The workflow vendors `three.module.js` + `OrbitControls.js` and rewrites the import map to local paths — it skips the download when the vendored files are already present.
