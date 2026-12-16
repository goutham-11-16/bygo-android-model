cmake_minimum_required(VERSION 3.20)
project(bygo_android_model LANGUAGES C CXX)

if(NOT DEFINED LLAMA_CPP_ROOT)
  message(FATAL_ERROR "Set LLAMA_CPP_ROOT to the pinned llama.cpp source directory")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)

if(ANDROID)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
endif()

add_subdirectory("${LLAMA_CPP_ROOT}" llama)

add_library(bygo_model SHARED
  common/wepm_gguf_io.cpp
  common/wepm_session.cpp
  gguf_backend/gguf_backend.cpp
  tokenizer/tokenizer.cpp
  language/language_engine.cpp
  embedding/embedding_engine.cpp
  decision/decision_engine.cpp
  image_processor/image_processor.cpp
  multimodal_projector/spatial_merger.cpp
  vision/vision_encoder.cpp
  mgvb/mgvb.cpp
  mgvb/multimodal_input.cpp
  search/text_chunker.cpp
  search/local_embedding_store.cpp
  search/hybrid_search.cpp
)

target_include_directories(bygo_model PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${LLAMA_CPP_ROOT}/include"
  "${LLAMA_CPP_ROOT}/ggml/include"
  "${LLAMA_CPP_ROOT}/vendor/stb"
  "${LLAMA_CPP_ROOT}/vendor"
)

target_link_libraries(bygo_model PUBLIC llama ggml ggml-base)
if(ANDROID)
  target_link_libraries(bygo_model PUBLIC log)
  add_library(wepm_jni SHARED jni/wepm_jni.cpp)
  target_link_libraries(wepm_jni PRIVATE bygo_model log)
endif()

add_executable(wepm_cli_test wepm_cli_test.cpp)
target_link_libraries(wepm_cli_test PRIVATE bygo_model)

add_executable(wepm_session_test wepm_session_test.cpp)
target_link_libraries(wepm_session_test PRIVATE bygo_model)

add_executable(wepm_search_test wepm_search_test.cpp)
target_link_libraries(wepm_search_test PRIVATE bygo_model)
