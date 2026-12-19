// SPDX-License-Identifier: MIT
// A binary built with -march=native uses whatever the build machine's CPU has (AVX-512 on a Zen 5, for instance) and dies
// with an illegal instruction on an older CPU. Include this header from a program's main file: a constructor that runs
// before the other static initialisers checks the instruction sets this build was compiled for against the CPU it runs
// on, and stops with a message that names the fix instead.
#pragma once
#if defined(__x86_64__) && defined(__GNUC__)
#include <cstdio>
#include <cstdlib>

namespace pnam {
namespace {
__attribute__((constructor(101))) void requireBuildCpu() {
	__builtin_cpu_init();
	const char* missing = nullptr;
#if defined(__AVX2__)
	if (!missing && !__builtin_cpu_supports("avx2")) missing = "AVX2";
#endif
#if defined(__FMA__)
	if (!missing && !__builtin_cpu_supports("fma")) missing = "FMA";
#endif
#if defined(__BMI2__)
	if (!missing && !__builtin_cpu_supports("bmi2")) missing = "BMI2";
#endif
#if defined(__AVX512F__)
	if (!missing && !__builtin_cpu_supports("avx512f")) missing = "AVX-512";
#endif
#if defined(__AVX512VL__)
	if (!missing && !__builtin_cpu_supports("avx512vl")) missing = "AVX-512VL";
#endif
#if defined(__AVX512BW__)
	if (!missing && !__builtin_cpu_supports("avx512bw")) missing = "AVX-512BW";
#endif
#if defined(__AVX512DQ__)
	if (!missing && !__builtin_cpu_supports("avx512dq")) missing = "AVX-512DQ";
#endif
	if (missing) {
		std::fprintf(stderr,
		             "error: this binary was built with -march=native on a CPU with %s, which this CPU does not have.\n"
		             "       Rebuild on this machine, or for any x86-64 CPU with AVX2 and FMA: cmake -DPNAM_NATIVE=OFF\n",
		             missing);
		std::_Exit(3);
	}
}
} // namespace
} // namespace pnam
#endif
