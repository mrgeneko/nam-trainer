// Compares two half_probe outputs: half_cmp a.bin b.bin <ydim> <gdim>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
	const size_t ny = std::atol(argv[3]), ng = std::atol(argv[4]);
	auto rd = [&](const char* p, double& l, std::vector<float>& y, std::vector<float>& g) {
		std::FILE* f = std::fopen(p, "rb");
		y.resize(ny); g.resize(ng);
		if (std::fread(&l, sizeof l, 1, f) != 1 || std::fread(y.data(), 4, ny, f) != ny || std::fread(g.data(), 4, ng, f) != ng) std::exit(3);
		std::fclose(f);
	};
	double la, lb; std::vector<float> ya, yb, ga, gb;
	rd(argv[1], la, ya, ga); rd(argv[2], lb, yb, gb);
	double yn = 0, yd = 0, gn = 0, gd = 0, gmaxrel = 0;
	for (size_t i = 0; i < ny; i++) { yn += double(ya[i]) * ya[i]; yd += double(ya[i] - yb[i]) * (ya[i] - yb[i]); }
	size_t worst = 0;
	for (size_t i = 0; i < ng; i++) { gn += double(ga[i]) * ga[i]; gd += double(ga[i] - gb[i]) * (ga[i] - gb[i]); }
	// per-parameter relative error against the gradient's rms, so tiny components don't dominate
	const double rms = std::sqrt(gn / ng);
	for (size_t i = 0; i < ng; i++) { const double r = std::fabs(ga[i] - gb[i]) / rms; if (r > gmaxrel) { gmaxrel = r; worst = i; } }
	// cosine of the two gradients
	double dot = 0, nb = 0;
	for (size_t i = 0; i < ng; i++) { dot += double(ga[i]) * gb[i]; nb += double(gb[i]) * gb[i]; }
	if (argc > 5) { // error per block of that many parameters
		const size_t blk = std::atol(argv[5]);
		for (size_t b0 = 0; b0 < ng; b0 += blk) {
			double n2 = 0, d2 = 0;
			for (size_t i = b0; i < std::min(ng, b0 + blk); i++) { n2 += double(ga[i]) * ga[i]; d2 += double(ga[i] - gb[i]) * (ga[i] - gb[i]); }
			std::printf("  params [%zu, %zu): |g| %.3e, rel err %.3e\n", b0, std::min(ng, b0 + blk), std::sqrt(n2), std::sqrt(d2 / (n2 > 0 ? n2 : 1)));
		}
	}
	std::printf("loss %.8g vs %.8g (rel %.2e)\noutput: rel L2 error %.3e (error vs signal)\ngradient: rel L2 error %.3e, cosine %.8f, worst |diff|/rms %.3e (param %zu)\n",
	            la, lb, std::fabs(la - lb) / la, std::sqrt(yd / yn), std::sqrt(gd / gn), dot / std::sqrt(gn * nb), gmaxrel, worst);
}
