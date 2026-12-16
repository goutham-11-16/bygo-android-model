#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace wepm {

enum class ErrorCode : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    IoError = 2,
    ModelLoadFailed = 3,
    ContextExceeded = 4,
    Cancelled = 5,
    InferenceFailed = 6,
    NotInitialized = 7,
    OutOfMemory = 8,
    Unsupported = 9,
};

struct Status {
    ErrorCode code = ErrorCode::Ok;
    std::string message;

    bool ok() const { return code == ErrorCode::Ok; }
    static Status Ok() { return {ErrorCode::Ok, ""}; }
    static Status Error(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

class CancelToken {
public:
    void cancel() { cancelled_.store(true, std::memory_order_release); }
    void reset() { cancelled_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancelled_.load(std::memory_order_acquire); }

private:
    std::atomic<bool> cancelled_{false};
};

enum class LogLevel : int32_t {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

using LogCallback = std::function<void(LogLevel, const std::string&)>;

inline constexpr const char* kProjectName = "byGo Android Model";
inline constexpr const char* kEngineName = "byGo Engine";
inline constexpr const char* kUpstreamModel = "Tencent WePocketModel 1.0 (2B)";

}  // namespace wepm

namespace bygo = wepm;
