// JNI bridge between the Android app and llama.cpp.
// Keeps one model + context loaded and reuses the KV cache between chat turns
// (only the part of the prompt that changed is re-processed).

#include <jni.h>
#include <algorithm>
#include <clocale>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "LocalAI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "LocalAI", __VA_ARGS__)
#else
#include <cstdio>
#define LOGI(...) (fprintf(stderr, __VA_ARGS__), fputc('\n', stderr))
#define LOGE(...) (fprintf(stderr, __VA_ARGS__), fputc('\n', stderr))
#endif

namespace {

struct Engine {
    llama_model *            model = nullptr;
    llama_context *          ctx   = nullptr;
    llama_sampler *          smpl  = nullptr;
    llama_batch_ext *        batch = nullptr;
    const llama_vocab *      vocab = nullptr;
    std::vector<llama_token> cached;   // tokens currently in the KV cache (seq 0)
    std::string              tmpl;     // chat template from the GGUF ("" -> chatml)
    std::mutex               mtx;
};

std::once_flag g_backend_once;

std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return {};
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

// Java's GetStringUTFChars returns "modified UTF-8" (emoji become surrogate pairs).
// Convert via a byte[] round-trip so the model always sees real UTF-8.
std::string jstr_utf8(JNIEnv * env, jstring s) {
    if (!s) return {};
    jclass strCls = env->FindClass("java/lang/String");
    jmethodID getBytes = env->GetMethodID(strCls, "getBytes", "(Ljava/lang/String;)[B");
    jstring charset = env->NewStringUTF("UTF-8");
    auto arr = (jbyteArray) env->CallObjectMethod(s, getBytes, charset);
    env->DeleteLocalRef(charset);
    env->DeleteLocalRef(strCls);
    if (!arr) return jstr(env, s);
    jsize n = env->GetArrayLength(arr);
    std::string out((size_t) n, '\0');
    env->GetByteArrayRegion(arr, 0, n, reinterpret_cast<jbyte *>(&out[0]));
    env->DeleteLocalRef(arr);
    return out;
}

// Length of the longest prefix of s that ends on a complete UTF-8 character.
size_t utf8_complete_len(const std::string & s) {
    size_t n = s.size();
    if (n == 0) return 0;
    // walk back over at most 3 continuation bytes to find the lead byte
    size_t i = n;
    int cont = 0;
    while (i > 0 && cont < 4) {
        unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) == 0x80) { --i; ++cont; continue; }
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        size_t have = n - (i - 1);
        return have >= need ? n : i - 1;
    }
    return n;
}

int process_tokens(Engine * e, const llama_token * toks, int n, llama_pos pos0, bool logits_last) {
    llama_batch_ext_clear(e->batch);
    for (int i = 0; i < n; ++i) {
        int idx = llama_batch_ext_add_token(e->batch, 0, toks[i]);
        if (idx < 0) return -100 + idx;
        llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(e->batch, idx, &p);
    }
    if (logits_last) llama_batch_ext_set_output_logits(e->batch, n - 1, true);
    return llama_process(e->ctx, LLAMA_PROCESS_TYPE_DECODE, e->batch);
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_kapish_localai_LlamaBridge_nativeSystemInfo(JNIEnv * env, jclass) {
    std::call_once(g_backend_once, [] { llama_backend_init(); });
    return env->NewStringUTF(llama_print_system_info());
}

JNIEXPORT jlong JNICALL
Java_com_kapish_localai_LlamaBridge_nativeLoad(JNIEnv * env, jclass, jstring jpath,
                                               jint nCtx, jint nThreads) {
    std::setlocale(LC_NUMERIC, "C");
    std::call_once(g_backend_once, [] { llama_backend_init(); });

    const std::string path = jstr(env, jpath);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // CPU build

    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) { LOGE("failed to load model %s", path.c_str()); return 0; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) nCtx;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_threads       = nThreads;
    cp.n_threads_batch = nThreads;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { LOGE("failed to create context"); llama_model_free(model); return 0; }

    auto * e = new Engine();
    e->model = model;
    e->ctx   = ctx;
    e->vocab = llama_model_get_vocab(model);
    e->batch = llama_batch_ext_init(ctx);
    const char * t = llama_model_chat_template(model, nullptr);
    e->tmpl = t ? t : "";

    e->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(e->smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(e->vocab), 64, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    LOGI("model loaded, n_ctx=%u threads=%d", llama_n_ctx(ctx), nThreads);
    return reinterpret_cast<jlong>(e);
}

// Returns "" on success, "CTX" if the prompt does not fit, or an error message.
JNIEXPORT jstring JNICALL
Java_com_kapish_localai_LlamaBridge_nativeGenerate(JNIEnv * env, jclass, jlong handle,
                                                   jobjectArray jroles, jobjectArray jcontents,
                                                   jint maxTokens, jobject callback) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return env->NewStringUTF("model not loaded");
    std::lock_guard<std::mutex> lock(e->mtx);

    jclass cbCls = env->GetObjectClass(callback);
    jmethodID onToken = env->GetMethodID(cbCls, "onToken", "([B)Z");
    if (!onToken) return env->NewStringUTF("callback missing onToken([B)Z");

    // 1. Format the chat with the model's own template
    const jsize n_msg = env->GetArrayLength(jroles);
    std::vector<std::string> roles(n_msg), contents(n_msg);
    std::vector<llama_chat_message> msgs(n_msg);
    for (jsize i = 0; i < n_msg; ++i) {
        auto r = (jstring) env->GetObjectArrayElement(jroles, i);
        auto c = (jstring) env->GetObjectArrayElement(jcontents, i);
        roles[i] = jstr(env, r);
        contents[i] = jstr_utf8(env, c);
        env->DeleteLocalRef(r);
        env->DeleteLocalRef(c);
    }
    size_t total = 0;
    for (jsize i = 0; i < n_msg; ++i) {
        msgs[i] = { roles[i].c_str(), contents[i].c_str() };
        total += contents[i].size();
    }
    const char * tmpl = e->tmpl.empty() ? nullptr : e->tmpl.c_str();
    std::vector<char> buf(total * 2 + 1024);
    int len = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
    if (len > (int) buf.size()) {
        buf.resize(len + 1);
        len = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
    }
    if (len < 0) {
        // template not supported by the built-in formatter -> fall back to ChatML
        len = llama_chat_apply_template("chatml", msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
        if (len > (int) buf.size()) {
            buf.resize(len + 1);
            len = llama_chat_apply_template("chatml", msgs.data(), msgs.size(), true, buf.data(), (int32_t) buf.size());
        }
        if (len < 0) return env->NewStringUTF("failed to apply chat template");
    }
    const std::string prompt(buf.data(), len);

    // 2. Tokenize
    int n_tok = -llama_tokenize(e->vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
    if (n_tok <= 0) return env->NewStringUTF("tokenize failed");
    std::vector<llama_token> tokens(n_tok);
    if (llama_tokenize(e->vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), n_tok, true, true) < 0)
        return env->NewStringUTF("tokenize failed");

    const int n_ctx = (int) llama_n_ctx(e->ctx);
    if ((int) tokens.size() + std::min(maxTokens, 256) >= n_ctx) return env->NewStringUTF("CTX");

    // 3. Reuse the common prefix already in the KV cache
    llama_memory_t mem = llama_get_memory(e->ctx);
    size_t common = 0;
    while (common < e->cached.size() && common < tokens.size() && e->cached[common] == tokens[common]) ++common;
    if (common == tokens.size()) --common;   // always evaluate at least one token to get logits
    if (!llama_memory_seq_rm(mem, 0, (llama_pos) common, -1)) {
        llama_memory_clear(mem, true);
        common = 0;
    }
    e->cached.resize(common);

    // 4. Prefill the rest in chunks of n_batch
    const int n_batch = (int) llama_n_batch(e->ctx);
    for (size_t i = common; i < tokens.size(); i += n_batch) {
        int n = (int) std::min<size_t>(n_batch, tokens.size() - i);
        bool last = (i + n == tokens.size());
        int ret = process_tokens(e, tokens.data() + i, n, (llama_pos) i, last);
        if (ret != 0) {
            llama_memory_clear(mem, true);
            e->cached.clear();
            return env->NewStringUTF(("decode failed (prefill), code " + std::to_string(ret)).c_str());
        }
        e->cached.insert(e->cached.end(), tokens.begin() + i, tokens.begin() + i + n);
    }

    // 5. Generate, streaming complete UTF-8 chunks back to Kotlin
    llama_sampler_reset(e->smpl);
    std::string pending;
    std::vector<char> piece(256);
    llama_pos pos = (llama_pos) e->cached.size();

    for (int t = 0; t < maxTokens; ++t) {
        llama_token tok = llama_sampler_sample(e->smpl, e->ctx, -1);
        if (llama_vocab_is_eog(e->vocab, tok)) break;

        int n = llama_token_to_piece(e->vocab, tok, piece.data(), (int32_t) piece.size(), 0, false);
        if (n < 0) {
            piece.resize(-n);
            n = llama_token_to_piece(e->vocab, tok, piece.data(), (int32_t) piece.size(), 0, false);
        }
        if (n > 0) pending.append(piece.data(), n);

        bool keepGoing = true;
        size_t ok = utf8_complete_len(pending);
        if (ok > 0) {
            jbyteArray arr = env->NewByteArray((jsize) ok);
            env->SetByteArrayRegion(arr, 0, (jsize) ok, reinterpret_cast<const jbyte *>(pending.data()));
            keepGoing = env->CallBooleanMethod(callback, onToken, arr);
            env->DeleteLocalRef(arr);
            if (env->ExceptionCheck()) { env->ExceptionClear(); keepGoing = false; }
            pending.erase(0, ok);
        }
        if (!keepGoing) break;
        if (pos + 1 >= n_ctx) break;

        int ret = process_tokens(e, &tok, 1, pos, true);
        if (ret != 0) {
            llama_memory_clear(mem, true);
            e->cached.clear();
            return env->NewStringUTF(("decode failed (gen), code " + std::to_string(ret)).c_str());
        }
        e->cached.push_back(tok);
        ++pos;
    }
    return env->NewStringUTF("");
}

JNIEXPORT void JNICALL
Java_com_kapish_localai_LlamaBridge_nativeReset(JNIEnv *, jclass, jlong handle) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return;
    std::lock_guard<std::mutex> lock(e->mtx);
    llama_memory_clear(llama_get_memory(e->ctx), true);
    e->cached.clear();
}

JNIEXPORT void JNICALL
Java_com_kapish_localai_LlamaBridge_nativeFree(JNIEnv *, jclass, jlong handle) {
    auto * e = reinterpret_cast<Engine *>(handle);
    if (!e) return;
    {
        std::lock_guard<std::mutex> lock(e->mtx);
        if (e->batch) llama_batch_ext_free(e->batch);
        if (e->smpl)  llama_sampler_free(e->smpl);
        if (e->ctx)   llama_free(e->ctx);
        if (e->model) llama_model_free(e->model);
    }
    delete e;
}

} // extern "C"
