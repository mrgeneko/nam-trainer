// SPDX-License-Identifier: MIT
#include "cpu_check.h"
#include <csignal>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "options.h"
#include "scan.h"
#include "trainer.h"

#include "json.h"
#include "pnam_version.h"

// the first signal asks for a stop after the current epoch; a second one ends the process
static void onSignal(int sig) {
	pnam::requestStop();
	std::signal(sig, SIG_DFL);
}

int main(int argc, char** argv) {
#if defined(__x86_64__) || defined(_M_X64)
	if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
		std::fputs("error: this build needs a processor with AVX2 and FMA (about 2014 or newer)\n", stderr);
		return 1;
	}
#endif
	if (argc == 2 && std::string(argv[1]) == "--version") {
		std::puts("pnam-train " PNAM_VERSION);
		return 0;
	}
	bool json = false; // read before parsing, so that option errors are reported the same way
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		json |= a == "--progress=json" || (a == "--progress" && i + 1 < argc && std::string(argv[i + 1]) == "json");
	}
	try {
		const pnam::Options opt = pnam::parseOptions(std::vector<std::string>(argv + 1, argv + argc));
		if (opt.help) {
			std::fputs(pnam::usageText().c_str(), stdout);
			return 0;
		}
		if (!opt.scanModel.empty()) return pnam::scan(opt);
		// param_train installs these for open-ended runs only; here every run can be stopped and keeps its best
		std::signal(SIGINT, onSignal);
		std::signal(SIGTERM, onSignal);
		return pnam::train(opt);
	} catch (const std::exception& e) {
		std::fprintf(stderr, "error: %s\n", e.what());
		if (json) {
			pnam::Json j = pnam::Json::object();
			j.set("event", "error").set("message", std::string(e.what()));
			std::printf("%s\n", j.dump().c_str());
		}
		return 1;
	}
}
