// SPDX-License-Identifier: MIT
// pnam-render MODEL.param.nam IN.wav OUT.wav [--tier WIDTH] [--params v1,v2,...]
#include "cpu_check.h"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>
#include <thread>

#include "audio_io.h"
#include "engine.h"
#include "export.h"
#include "pnam_version.h"

int main(int argc, char** argv) {
	if (argc == 2 && std::string(argv[1]) == "--version") {
		std::puts("pnam-render " PNAM_VERSION);
		return 0;
	}
	try {
		if (argc < 4) {
			std::fprintf(stderr, "usage: pnam-render MODEL.param.nam IN.wav OUT.wav [--tier WIDTH] [--params v1,v2,..]\n");
			return 2;
		}
		const pnam::NamModel m = pnam::readNam(argv[1]);
		int tier = static_cast<int>(m.layouts.size()) - 1;
		std::vector<float> knobs(m.paramDefaults.begin(), m.paramDefaults.end());
		for (int i = 4; i < argc; i += 2) {
			const std::string a = argv[i];
			if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
			if (a == "--tier") {
				char* end = nullptr;
				const long width = std::strtol(argv[i + 1], &end, 10);
				if (end == argv[i + 1] || *end) throw std::runtime_error("--tier needs a channel width");
				tier = -1;
				for (size_t t = 0; t < m.layouts.size(); t++)
					if (m.layouts[t].C == width) tier = static_cast<int>(t);
				if (tier < 0) throw std::runtime_error("no such tier in this file");
			} else if (a == "--params") {
				std::stringstream s(argv[i + 1]);
				std::string v;
				knobs.clear();
				while (std::getline(s, v, ',')) knobs.push_back(std::stof(v));
				if (knobs.size() != m.paramNames.size()) throw std::runtime_error("wrong number of --params");
			} else {
				throw std::runtime_error("unknown option " + a);
			}
		}
		int rate = 48000;
		const auto in = pnam::readWav(argv[2], &rate);
		pnam::Engine engine(m.layouts, static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
		pnam::writeWavFloat(argv[3], engine.render(tier, m.weights[tier], in, knobs), rate);
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "error: %s\n", e.what());
		return 1;
	}
}
