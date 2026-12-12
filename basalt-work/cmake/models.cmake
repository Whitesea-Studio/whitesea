# The models a build contains. Adding a model is one word in WHITESEA_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace whitesea::models::<arch>, with make_adapter()), gated by
# `if(WHITESEA_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
# ours/hook-5: 这个项目只服务 DeepSeek-V4.1-Flash。上游原本是 9 个模型的全集
#   (qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next)
# 删掉其他 8 个，是为了「一对一的维护成本」：支持的越少，将来出问题的地方越少。
# 要恢复某个模型：把名字加回这一行，再把它在 src/models/ 下的目录从
#   C:\merge\removed-models\ 挪回来。
set(WHITESEA_BUILTIN_MODELS deepseek41)

# WHITESEA_MODELS is required, with no default: a configure that leaves it out stops and says how to set it. "all" follows
# WHITESEA_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list: a list
# would stay in the folder and leave every newer model out. A folder that already holds a value keeps it.
set(WHITESEA_MODELS "" CACHE STRING
    "Models to build (required): all, or a semicolon list from: ${WHITESEA_BUILTIN_MODELS}")
string(REPLACE ";" ", " _whitesea_valid "${WHITESEA_BUILTIN_MODELS}")
if(NOT WHITESEA_MODELS)
  message(FATAL_ERROR "WHITESEA_MODELS is not set: pass -DWHITESEA_MODELS=all to build every model, or a semicolon list "
                      "from: ${_whitesea_valid} (quote the list, as in \"-DWHITESEA_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(WHITESEA_MODELS STREQUAL "all")
  set(WHITESEA_MODELS ${WHITESEA_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES WHITESEA_MODELS)
foreach(_m IN LISTS WHITESEA_MODELS)
  if(NOT _m IN_LIST WHITESEA_BUILTIN_MODELS)
    message(FATAL_ERROR "WHITESEA_MODELS names '${_m}', which is not a Whitesea model. Valid: all, ${_whitesea_valid}")
  endif()
endforeach()

foreach(_m IN LISTS WHITESEA_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST WHITESEA_MODELS)
    set(WHITESEA_MODEL_${_up} ON)
  else()
    set(WHITESEA_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "whitesea: models ${WHITESEA_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_whitesea_registrations "")
foreach(_m IN LISTS WHITESEA_MODELS)
  string(APPEND _whitesea_registrations "WHITESEA_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_whitesea_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _whitesea_known "${WHITESEA_BUILTIN_MODELS}")
string(REPLACE ";" "," _whitesea_built "${WHITESEA_MODELS}")
