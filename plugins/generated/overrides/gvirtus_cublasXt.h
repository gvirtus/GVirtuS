/**
 * cublasXt.h includes cublas_v2.h, which refuses to follow cublas.h. Here both the
 * original and the current interfaces are needed: cublas_v2.h only renames.
 */
#pragma once
#include <cublas.h>
#define CUBLAS_V2_H_
#include <cublasXt.h>
