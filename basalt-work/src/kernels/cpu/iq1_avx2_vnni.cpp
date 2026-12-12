// src/kernels/cpu/iq1_avx2_vnni.cpp - iq1_avx2_rows.inc built for AVX-VNNI + BMI2 (vpdpbusd + pdep grid index).
// Only called behind cpu_avxvnni_ok().
#include "whitesea/kernels/cpu/iq1_avx2.hpp"

#include "whitesea/ggml/ggml.h"
#include "whitesea/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "whitesea/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define WHITESEA_IQ1_VNNI 1
#define WHITESEA_IQ1_BMI2 1
#define WHITESEA_IQ1_EXPORT(name) name##_vnni
#include "iq1_avx2_rows.inc"
