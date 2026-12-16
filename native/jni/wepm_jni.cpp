#include "common/wepm_session.h"

#include <jni.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::mutex g_session_mutex;
std::unique_ptr<wepm::WePMSession> g_session;

wepm::WePMSession* get_or_create_session() {
    std::lock_guard<std::mutex> lock(g_session_mutex);
    if (!g_session) {
        g_session = std::make_unique<wepm::WePMSession>();
    }
    return g_session.get();
}

std::string jstring_to_std(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

jfloatArray vec_to_jfloat_array(JNIEnv* env, const std::vector<float>& v) {
    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(v.size()));
    if (!arr) return nullptr;
    if (!v.empty()) {
        env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(v.size()), v.data());
    }
    return arr;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_tencent_wepm_WePocketNative_nativeInitialize(
    JNIEnv* env, jclass, jstring modelDirectory, jstring configuration, jobject progressCallback) {
    auto* session = get_or_create_session();
    const std::string dir = jstring_to_std(env, modelDirectory);
    const std::string cfg = jstring_to_std(env, configuration);

    jmethodID on_progress = nullptr;
    if (progressCallback) {
        jclass cls = env->GetObjectClass(progressCallback);
        if (cls) {
            on_progress = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            env->DeleteLocalRef(cls);
        }
    }

    wepm::ProgressCallback cb = nullptr;
    if (progressCallback && on_progress) {
        cb = [env, progressCallback, on_progress](int32_t pct, const std::string& msg) {
            jstring jmsg = env->NewStringUTF(msg.c_str());
            env->CallVoidMethod(progressCallback, on_progress, static_cast<jint>(pct), jmsg);
            if (jmsg) env->DeleteLocalRef(jmsg);
        };
    }

    wepm::Status st = session->initialize(dir, cfg, cb);
    return static_cast<jint>(st.code);
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeGenerate(
    JNIEnv* env, jclass, jstring prompt, jstring imagePath, jstring generationConfig, jobject tokenCallback) {
    auto* session = get_or_create_session();
    const std::string p = jstring_to_std(env, prompt);
    const std::string img = jstring_to_std(env, imagePath);
    const std::string gcfg = jstring_to_std(env, generationConfig);

    jmethodID on_token = nullptr;
    if (tokenCallback) {
        jclass cls = env->GetObjectClass(tokenCallback);
        if (cls) {
            on_token = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;I)V");
            env->DeleteLocalRef(cls);
        }
    }

    wepm::TokenStreamCallback cb = nullptr;
    if (tokenCallback && on_token) {
        cb = [env, tokenCallback, on_token](const std::string& piece, int32_t token_id) {
            jstring jpiece = env->NewStringUTF(piece.c_str());
            env->CallVoidMethod(tokenCallback, on_token, jpiece, static_cast<jint>(token_id));
            if (jpiece) env->DeleteLocalRef(jpiece);
        };
    }

    std::string result = session->generate(p, img, gcfg, cb);
    return env->NewStringUTF(result.c_str());
}

JNIEXPORT jfloatArray JNICALL
Java_com_tencent_wepm_WePocketNative_nativeEmbedText(
    JNIEnv* env, jclass, jstring text, jint dimension) {
    auto* session = get_or_create_session();
    std::vector<float> vec;
    wepm::Status st = session->embed_text(jstring_to_std(env, text), static_cast<int>(dimension), vec);
    if (!st.ok()) {
        return vec_to_jfloat_array(env, {});
    }
    return vec_to_jfloat_array(env, vec);
}

JNIEXPORT jfloatArray JNICALL
Java_com_tencent_wepm_WePocketNative_nativeEmbedImage(
    JNIEnv* env, jclass, jstring imagePath, jint dimension) {
    auto* session = get_or_create_session();
    std::vector<float> vec;
    wepm::Status st = session->embed_image(jstring_to_std(env, imagePath), static_cast<int>(dimension), vec);
    if (!st.ok()) {
        return vec_to_jfloat_array(env, {});
    }
    return vec_to_jfloat_array(env, vec);
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeDecision(
    JNIEnv* env, jclass, jstring requestJson) {
    auto* session = get_or_create_session();
    std::string result = session->decision(jstring_to_std(env, requestJson));
    return env->NewStringUTF(result.c_str());
}

JNIEXPORT void JNICALL
Java_com_tencent_wepm_WePocketNative_nativeCancel(JNIEnv*, jclass) {
    auto* session = get_or_create_session();
    session->cancel();
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeGetStatus(JNIEnv* env, jclass) {
    auto* session = get_or_create_session();
    std::string st = session->get_status_json();
    return env->NewStringUTF(st.c_str());
}

JNIEXPORT void JNICALL
Java_com_tencent_wepm_WePocketNative_nativeUnload(JNIEnv*, jclass) {
    std::lock_guard<std::mutex> lock(g_session_mutex);
    if (g_session) {
        g_session->unload();
        g_session.reset();
    }
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativePerformOCR(
    JNIEnv* env, jclass, jstring imagePath, jint maxNewTokens) {
    auto* session = get_or_create_session();
    std::string res = session->perform_ocr(jstring_to_std(env, imagePath), static_cast<int>(maxNewTokens));
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jint JNICALL
Java_com_tencent_wepm_WePocketNative_nativeIndexDocument(
    JNIEnv* env, jclass, jstring docId, jstring text, jstring metadataJson,
    jint chunkSize, jint overlap, jint dimension) {
    auto* session = get_or_create_session();
    wepm::ChunkConfig cfg{static_cast<size_t>(chunkSize), static_cast<size_t>(overlap)};
    wepm::Status st = session->index_document(
        jstring_to_std(env, docId), jstring_to_std(env, text),
        jstring_to_std(env, metadataJson), cfg, static_cast<int>(dimension));
    return static_cast<jint>(st.code);
}

JNIEXPORT jint JNICALL
Java_com_tencent_wepm_WePocketNative_nativeIndexImage(
    JNIEnv* env, jclass, jstring docId, jstring imagePath, jstring metadataJson, jint dimension) {
    auto* session = get_or_create_session();
    wepm::Status st = session->index_image(
        jstring_to_std(env, docId), jstring_to_std(env, imagePath),
        jstring_to_std(env, metadataJson), static_cast<int>(dimension));
    return static_cast<jint>(st.code);
}

JNIEXPORT jint JNICALL
Java_com_tencent_wepm_WePocketNative_nativeUpdateDocument(
    JNIEnv* env, jclass, jstring docId, jstring text, jstring metadataJson,
    jint chunkSize, jint overlap, jint dimension) {
    auto* session = get_or_create_session();
    wepm::ChunkConfig cfg{static_cast<size_t>(chunkSize), static_cast<size_t>(overlap)};
    wepm::Status st = session->update_document(
        jstring_to_std(env, docId), jstring_to_std(env, text),
        jstring_to_std(env, metadataJson), cfg, static_cast<int>(dimension));
    return static_cast<jint>(st.code);
}

JNIEXPORT jint JNICALL
Java_com_tencent_wepm_WePocketNative_nativeRemoveDocument(
    JNIEnv* env, jclass, jstring docId) {
    auto* session = get_or_create_session();
    return static_cast<jint>(session->remove_document(jstring_to_std(env, docId)).code);
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeSearchDocuments(
    JNIEnv* env, jclass, jstring queryText, jint topK, jfloat minSimilarity,
    jstring metadataFilterJson, jfloat semanticWeight, jfloat keywordWeight) {
    auto* session = get_or_create_session();
    std::string res = session->search_documents(
        jstring_to_std(env, queryText), static_cast<int>(topK), minSimilarity,
        jstring_to_std(env, metadataFilterJson), semanticWeight, keywordWeight);
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeSearchImages(
    JNIEnv* env, jclass, jstring queryText, jint topK, jfloat minSimilarity,
    jstring metadataFilterJson) {
    auto* session = get_or_create_session();
    std::string res = session->search_images(
        jstring_to_std(env, queryText), static_cast<int>(topK), minSimilarity,
        jstring_to_std(env, metadataFilterJson));
    return env->NewStringUTF(res.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_tencent_wepm_WePocketNative_nativeCrossModalSearch(
    JNIEnv* env, jclass, jstring queryText, jstring queryImagePath,
    jint targetModality, jint topK, jfloat minSimilarity, jstring metadataFilterJson) {
    auto* session = get_or_create_session();
    std::string res = session->cross_modal_search(
        jstring_to_std(env, queryText), jstring_to_std(env, queryImagePath),
        static_cast<int>(targetModality), static_cast<int>(topK),
        minSimilarity, jstring_to_std(env, metadataFilterJson));
    return env->NewStringUTF(res.c_str());
}

}  // extern "C"
