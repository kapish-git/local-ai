package com.kapish.localai

import android.app.Activity
import android.app.ActivityManager
import android.app.DownloadManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread

class MainActivity : Activity() {

    companion object {
        const val DEFAULT_MODEL_URL =
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
        const val N_CTX = 4096
        const val MAX_REPLY_TOKENS = 768
        const val PICK_GGUF = 42
    }

    private val ui = Handler(Looper.getMainLooper())
    private val prefs by lazy { getSharedPreferences("localai", Context.MODE_PRIVATE) }

    // state
    private var handle = 0L
    @Volatile private var generating = false
    @Volatile private var stopRequested = false
    private val history = ArrayList<Pair<String, String>>()   // role -> content

    // views
    private lateinit var status: TextView
    private lateinit var setupPanel: LinearLayout
    private lateinit var urlInput: EditText
    private lateinit var progress: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var chatScroll: ScrollView
    private lateinit var chatList: LinearLayout
    private lateinit var input: EditText
    private lateinit var sendBtn: Button
    private lateinit var webToggle: CheckBox

    private val dp by lazy { resources.displayMetrics.density }
    private fun px(v: Int) = (v * dp).toInt()

    // ---------------------------------------------------------------- lifecycle

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        status.text = "Ready"

        val path = prefs.getString("model_path", null)
        val pendingDownload = prefs.getLong("download_id", -1L)
        when {
            path != null && File(path).exists() -> loadModel(path)
            pendingDownload != -1L -> { showSetup(true); pollDownload(pendingDownload) }
            else -> showSetup(true)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopRequested = true
        // free in background once any generation stops
        val h = handle
        handle = 0L
        if (h != 0L) thread { while (generating) Thread.sleep(50); LlamaBridge.nativeFree(h) }
    }

    // ---------------------------------------------------------------- UI

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#F4F5F7"))
        }

        // top bar
        val top = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(16), px(10), px(8), px(10))
            setBackgroundColor(Color.parseColor("#1F2937"))
        }
        val titleCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        titleCol.addView(TextView(this).apply {
            text = "Local AI"; textSize = 19f; setTextColor(Color.WHITE); typeface = Typeface.DEFAULT_BOLD
        })
        status = TextView(this).apply { textSize = 12f; setTextColor(Color.parseColor("#9CA3AF")) }
        titleCol.addView(status)
        top.addView(titleCol, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        top.addView(smallButton("New chat") { newChat() })
        top.addView(smallButton("Model") { showSetup(setupPanel.visibility != View.VISIBLE) })
        root.addView(top)

        // model setup panel
        setupPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(16), px(12), px(16), px(12))
            setBackgroundColor(Color.WHITE)
            visibility = View.GONE
        }
        setupPanel.addView(TextView(this).apply {
            text = "Model (GGUF). A 3B model at Q4 is ~2 GB — use Wi-Fi."
            textSize = 13f; setTextColor(Color.DKGRAY)
        })
        urlInput = EditText(this).apply {
            setText(prefs.getString("model_url", DEFAULT_MODEL_URL))
            textSize = 12f
            inputType = InputType.TYPE_TEXT_VARIATION_URI
            isSingleLine = false; maxLines = 3
        }
        setupPanel.addView(urlInput)
        val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        btnRow.addView(Button(this).apply { text = "Download"; setOnClickListener { startDownload() } },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        btnRow.addView(Button(this).apply { text = "Pick .gguf file"; setOnClickListener { pickFile() } },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        setupPanel.addView(btnRow)
        progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000; visibility = View.GONE
        }
        setupPanel.addView(progress)
        progressText = TextView(this).apply { textSize = 12f; setTextColor(Color.GRAY) }
        setupPanel.addView(progressText)
        root.addView(setupPanel)

        // chat
        chatList = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(10), px(10), px(10), px(10))
        }
        chatScroll = ScrollView(this).apply { addView(chatList); isFillViewport = true }
        root.addView(chatScroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        // input bar
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(8), px(6), px(8), px(6))
            setBackgroundColor(Color.WHITE)
        }
        webToggle = CheckBox(this).apply {
            text = "Web"; isChecked = prefs.getBoolean("web", true)
            setOnCheckedChangeListener { _, c -> prefs.edit().putBoolean("web", c).apply() }
        }
        bar.addView(webToggle)
        input = EditText(this).apply {
            hint = "Ask anything…"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or
                    InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            maxLines = 5
            imeOptions = EditorInfo.IME_ACTION_SEND
        }
        bar.addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        sendBtn = Button(this).apply { text = "Send"; setOnClickListener { onSendOrStop() } }
        bar.addView(sendBtn)
        root.addView(bar)

        // keep content clear of status bar, nav bar and keyboard (edge-to-edge on Android 15+)
        root.setOnApplyWindowInsetsListener { v, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
                v.setPadding(i.left, i.top, i.right, i.bottom)
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(insets.systemWindowInsetLeft, insets.systemWindowInsetTop,
                    insets.systemWindowInsetRight, insets.systemWindowInsetBottom)
            }
            insets
        }
        setContentView(root)
        addBubble("assistant", "Hi! I run fully on your phone. Turn on \"Web\" to let me look things up online first.")
    }

    private fun smallButton(label: String, onClick: () -> Unit) = Button(this).apply {
        text = label; textSize = 12f; isAllCaps = false
        setOnClickListener { onClick() }
    }

    private fun addBubble(role: String, text: String): TextView {
        val isUser = role == "user"
        val tv = TextView(this).apply {
            this.text = text
            textSize = 15.5f
            setTextIsSelectable(true)
            setTextColor(if (isUser) Color.WHITE else Color.parseColor("#111827"))
            setPadding(px(12), px(9), px(12), px(9))
            background = GradientDrawable().apply {
                cornerRadius = px(14).toFloat()
                setColor(if (isUser) Color.parseColor("#2563EB") else Color.WHITE)
            }
        }
        val lp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = if (isUser) Gravity.END else Gravity.START
            topMargin = px(5); bottomMargin = px(5)
            if (isUser) leftMargin = px(48) else rightMargin = px(32)
        }
        chatList.addView(tv, lp)
        scrollToBottom()
        return tv
    }

    private fun addNote(text: String) {
        chatList.addView(TextView(this).apply {
            this.text = text; textSize = 12f; setTextColor(Color.GRAY)
            setPadding(px(6), px(2), px(6), px(2))
        })
        scrollToBottom()
    }

    private fun scrollToBottom() = chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }

    private fun showSetup(show: Boolean) {
        setupPanel.visibility = if (show) View.VISIBLE else View.GONE
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_LONG).show()

    // ---------------------------------------------------------------- model download / pick

    private fun modelFile() = File(getExternalFilesDir(null) ?: filesDir, "model.gguf")

    private fun startDownload() {
        val url = urlInput.text.toString().trim()
        if (!url.startsWith("http")) { toast("Enter a valid URL"); return }
        prefs.edit().putString("model_url", url).apply()
        unloadModel()
        modelFile().delete()

        val dm = getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
        val req = DownloadManager.Request(Uri.parse(url))
            .setTitle("Local AI model")
            .setDescription(url.substringAfterLast('/'))
            .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
            .setDestinationInExternalFilesDir(this, null, "model.gguf")
            .setAllowedOverMetered(true)
        val id = dm.enqueue(req)
        prefs.edit().putLong("download_id", id).apply()
        pollDownload(id)
    }

    private fun pollDownload(id: Long) {
        val dm = getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
        progress.visibility = View.VISIBLE
        val tick = object : Runnable {
            override fun run() {
                dm.query(DownloadManager.Query().setFilterById(id)).use { c ->
                    if (!c.moveToFirst()) {
                        progressText.text = "Download not found — tap Download again."
                        prefs.edit().remove("download_id").apply()
                        progress.visibility = View.GONE
                        return
                    }
                    val st = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
                    val done = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR))
                    val total = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES))
                    when (st) {
                        DownloadManager.STATUS_SUCCESSFUL -> {
                            prefs.edit().remove("download_id").apply()
                            progress.visibility = View.GONE
                            progressText.text = "Downloaded."
                            val f = modelFile()
                            prefs.edit().putString("model_path", f.absolutePath).apply()
                            loadModel(f.absolutePath)
                            return
                        }
                        DownloadManager.STATUS_FAILED -> {
                            val reason = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON))
                            prefs.edit().remove("download_id").apply()
                            progress.visibility = View.GONE
                            progressText.text = "Download failed (code $reason). Check the URL / storage and retry."
                            return
                        }
                        else -> {
                            if (total > 0) progress.progress = (done * 1000 / total).toInt()
                            progressText.text = "Downloading: %.0f / %.0f MB".format(done / 1e6, if (total > 0) total / 1e6 else 0.0) +
                                    if (st == DownloadManager.STATUS_PAUSED) " (paused – waiting for network)" else ""
                        }
                    }
                }
                ui.postDelayed(this, 700)
            }
        }
        ui.post(tick)
    }

    private fun pickFile() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        @Suppress("DEPRECATION")
        startActivityForResult(i, PICK_GGUF)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != PICK_GGUF || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        unloadModel()
        progress.visibility = View.VISIBLE
        progress.isIndeterminate = true
        progressText.text = "Copying model into the app…"
        thread {
            try {
                val out = modelFile()
                contentResolver.openInputStream(uri)!!.use { inp ->
                    out.outputStream().use { o ->
                        val buf = ByteArray(1 shl 20)
                        var copied = 0L
                        while (true) {
                            val n = inp.read(buf)
                            if (n < 0) break
                            o.write(buf, 0, n)
                            copied += n
                            if (copied % (50L shl 20) < (1 shl 20))
                                ui.post { progressText.text = "Copying: %.0f MB".format(copied / 1e6) }
                        }
                    }
                }
                prefs.edit().putString("model_path", out.absolutePath).apply()
                ui.post {
                    progress.isIndeterminate = false; progress.visibility = View.GONE
                    progressText.text = "Copied."
                    loadModel(out.absolutePath)
                }
            } catch (e: Exception) {
                ui.post {
                    progress.isIndeterminate = false; progress.visibility = View.GONE
                    progressText.text = "Copy failed: ${e.message}"
                }
            }
        }
    }

    // ---------------------------------------------------------------- model load

    private fun threadCount(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        return when {
            cores >= 8 -> 4      // typical 1+3 or 2+2 big/performance cores
            cores >= 6 -> 4
            else -> maxOf(2, cores - 1)
        }
    }

    private fun loadModel(path: String) {
        val f = File(path)
        if (!f.exists() || f.length() < 50_000_000) {
            toast("Model file missing or too small"); showSetup(true); return
        }
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val ramGb = mi.totalMem / 1e9
        if (f.length() > mi.totalMem * 0.45) {
            addNote("⚠️ This phone has %.1f GB RAM; a %.1f GB model may be slow or crash. Try a 1B model.".format(ramGb, f.length() / 1e9))
        }
        unloadModel()
        status.text = "Loading model (%.1f GB)…".format(f.length() / 1e9)
        sendBtn.isEnabled = false
        val threads = threadCount()
        thread {
            val h = try { LlamaBridge.nativeLoad(path, N_CTX, threads) } catch (t: Throwable) { 0L }
            ui.post {
                sendBtn.isEnabled = true
                if (h == 0L) {
                    status.text = "Failed to load model"
                    addNote("Couldn't load this file. Make sure it's a valid .gguf chat model.")
                    showSetup(true)
                } else {
                    handle = h
                    status.text = "${f.name} • $threads threads • offline"
                    showSetup(false)
                }
            }
        }
    }

    private fun unloadModel() {
        val h = handle
        handle = 0L
        if (h != 0L) {
            stopRequested = true
            thread { while (generating) Thread.sleep(30); LlamaBridge.nativeFree(h) }
        }
    }

    private fun newChat() {
        if (generating) return
        history.clear()
        chatList.removeAllViews()
        if (handle != 0L) { val h = handle; thread { LlamaBridge.nativeReset(h) } }
        addBubble("assistant", "New chat. Ask me anything.")
    }

    // ---------------------------------------------------------------- chat

    private fun systemPrompt(): String {
        val date = SimpleDateFormat("EEEE, d MMMM yyyy", Locale.ENGLISH).format(Date())
        return "You are Local AI, a helpful assistant running offline on the user's Android phone. " +
                "Today is $date. Be concise and accurate. If you are unsure, say so. " +
                "When web results are provided, base your answer on them and cite sources like [1], [2]."
    }

    private fun onSendOrStop() {
        if (generating) { stopRequested = true; return }
        val text = input.text.toString().trim()
        if (text.isEmpty()) return
        if (handle == 0L) { toast("Load a model first"); showSetup(true); return }

        input.setText("")
        addBubble("user", text)
        val bubble = addBubble("assistant", "…")
        generating = true
        stopRequested = false
        sendBtn.text = "Stop"
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val useWeb = webToggle.isChecked
        val h = handle

        thread {
            // 1. optional web search
            var userContent = text
            if (useWeb) {
                ui.post { status.text = "Searching the web…" }
                val results = try { WebSearch.search(text) } catch (e: Exception) { emptyList() }
                if (results.isNotEmpty()) {
                    val block = WebSearch.asPromptBlock(results)
                    userContent = "Web search results:\n$block\n\nUsing the results above where relevant, answer: $text"
                    ui.post {
                        addNote("🌐 " + results.take(5).mapIndexed { i, r ->
                            "[${i + 1}] " + (try { java.net.URL(r.url).host.removePrefix("www.") } catch (e: Exception) { r.title })
                        }.joinToString("  "))
                    }
                } else {
                    ui.post { addNote("🌐 No web results (offline?) — answering from the model only.") }
                }
            }

            // 2. generate; drop oldest turns if the prompt doesn't fit
            ui.post { status.text = "Thinking…" }
            val reply = StringBuilder()
            val start = System.currentTimeMillis()
            var nChunks = 0
            var keep = history.size
            var err: String
            while (true) {
                val msgs = ArrayList<Pair<String, String>>()
                msgs += "system" to systemPrompt()
                msgs += history.takeLast(keep)
                msgs += "user" to userContent
                err = LlamaBridge.nativeGenerate(
                    h,
                    msgs.map { it.first }.toTypedArray(),
                    msgs.map { it.second }.toTypedArray(),
                    MAX_REPLY_TOKENS
                ) { bytes ->
                    reply.append(String(bytes, Charsets.UTF_8))
                    nChunks++
                    val snapshot = reply.toString()
                    ui.post { bubble.text = snapshot; scrollToBottom() }
                    !stopRequested
                }
                if (err != "CTX") break
                if (keep > 0) { keep = maxOf(0, keep - 2); continue }
                if (userContent.length > 1500) { userContent = userContent.takeLast(1500); continue }
                break
            }
            val secs = (System.currentTimeMillis() - start) / 1000.0

            ui.post {
                generating = false
                sendBtn.text = "Send"
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                if (err.isNotEmpty()) {
                    bubble.text = if (err == "CTX") "Message too long for the model's memory." else "Error: $err"
                    status.text = "Error"
                } else {
                    val out = reply.toString().trim()
                    bubble.text = if (out.isEmpty()) "(no reply)" else out
                    history += "user" to text          // store the plain question to save context
                    history += "assistant" to out
                    status.text = "≈%.1f tok/s • offline model%s".format(
                        if (secs > 0) nChunks / secs else 0.0, if (useWeb) " + web" else "")
                }
            }
        }
    }
}
