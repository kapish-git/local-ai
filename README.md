# Local AI — offline 3B chat model on Android, with optional web search

- Runs a GGUF model (default **Llama 3.2 3B Instruct, Q4_K_M, ~2 GB**) fully on the phone via llama.cpp
- **Web** toggle: searches DuckDuckGo (Wikipedia fallback) and feeds the results to the model, which cites them as [1], [2]
- Model is downloaded on first launch (or pick a `.gguf` file already on the phone), so the APK itself is small
- Streaming replies, Stop button, multi-turn chat with KV-cache reuse (follow-ups start fast)

## Get the APK (no Android Studio needed)

1. Create a new **empty** GitHub repo (public or private).
2. Upload everything in this folder (keep the `.github` folder) — via `git push` or GitHub's "Upload files".
3. Open the repo's **Actions** tab → the **Build APK** run starts automatically (~15–25 min first time).
4. When it's green, open **Releases** (right side of the repo page) → download `LocalAI.apk` on your phone.
5. Install it (allow "Install unknown apps" for your browser/file manager when asked).

```bash
cd LocalAI
git init && git add . && git commit -m "Local AI app"
git branch -M main
git remote add origin https://github.com/<you>/local-ai.git
git push -u origin main
```

## First run
1. Tap **Download** (use Wi-Fi). Progress shows in the app and the notification bar.
2. When it finishes, the model loads automatically (10–30 s).
3. Chat. Keep **Web** on for current info; turn it off for fully offline use.

Other models — paste any direct `.gguf` URL in the Model panel, e.g.
- Qwen 2.5 3B: `https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf`
- Llama 3.2 1B (for 4 GB phones): `https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf`

## Requirements
- Android 8.0+, 64-bit ARM phone
- 3B model: 6 GB RAM minimum, 8 GB+ recommended. Expect roughly 5–15 tokens/s.

## Build locally (optional)
Android Studio (or SDK + NDK + CMake), then:
```bash
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cd third_party/llama.cpp && git checkout c0bdc415ba4e845d6d26dc952148a2be50bd4201 && cd ../..
gradle :app:assembleRelease      # APK → app/build/outputs/apk/release/
```

## Project layout
```
app/src/main/cpp/llama_jni.cpp      JNI bridge: load model, chat template, KV-cache reuse, streaming
app/src/main/cpp/CMakeLists.txt     builds llama.cpp (CPU, armv8.2 dotprod/fp16) + bridge
app/src/main/java/.../MainActivity.kt   UI, model download, chat loop, context trimming
app/src/main/java/.../WebSearch.kt      key-free DuckDuckGo/Wikipedia search
.github/workflows/build-apk.yml         cloud build → APK in Releases
```

## Ideas for next steps
- Swap the web search for your own FastAPI/Lambda endpoint (Brave/Tavily API key stays server-side)
- Fine-tune with LoRA on your own data, convert to GGUF, paste its URL in the app
- Let the model decide when to search (tool calling) instead of the manual toggle
