package com.kapish.localai

/** Thin Kotlin wrapper over the JNI functions in llama_jni.cpp. */
object LlamaBridge {

    fun interface TokenCallback {
        /** Called with complete UTF-8 bytes of new text. Return false to stop generating. */
        fun onToken(bytes: ByteArray): Boolean
    }

    init {
        System.loadLibrary("localai")
    }

    @JvmStatic external fun nativeSystemInfo(): String
    @JvmStatic external fun nativeLoad(path: String, nCtx: Int, nThreads: Int): Long
    @JvmStatic external fun nativeGenerate(
        handle: Long,
        roles: Array<String>,
        contents: Array<String>,
        maxTokens: Int,
        callback: TokenCallback
    ): String
    @JvmStatic external fun nativeReset(handle: Long)
    @JvmStatic external fun nativeFree(handle: Long)
}
