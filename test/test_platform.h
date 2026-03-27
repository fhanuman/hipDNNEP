// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

inline std::wstring ToWide(const char* s) {
  if (!s || !*s) return {};
  int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
  std::wstring ws(len - 1, 0);
  MultiByteToWideChar(CP_UTF8, 0, s, -1, ws.data(), len);
  return ws;
}

#define ORT_PATH(p) ToWide(p).c_str()
#else
#define ORT_PATH(p) (p)
#endif
