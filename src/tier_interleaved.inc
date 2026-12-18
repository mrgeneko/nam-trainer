// SPDX-License-Identifier: MIT
// Channel-interleaved ([time][channel]) tier; used on ARM. Included by model.cpp inside its anonymous namespace.
// C is the kernel width. With PADDED the model has fewer channels (lo.C): the extra ones get zero weights and stay
// zero, which computes exactly the narrower model.
template <int C, bool PADDED> class TierImpl final : public Tier {
	using KN = Kern<C>;
	using V = typename KN::V;
	static constexpr int VW = KN::VW, R = KN::R, S = KN::S;
	static constexpr int HK = HEAD_KERNEL;
	static constexpr int pad(int i) { return (KERNEL[i] - 1) * DILATION[i]; }

	struct Layer {
		// weights in kernel layout: wf[k][j][i], wt[k][i][j] (tap order reversed); gradients in wf layout
		std::vector<float> wf, wt, gwf, l1f, l1t, gl1, x, hpre, dh;
		float mix[C]{}, gmix[C]{}, bias[C]{}, gbias[C]{}, l1b[C]{}, gl1b[C]{}, gamma[C]{}, beta[C]{}, dg[C]{}, db[C]{};
		float gfac[C]{}, bfac[C]{}; // d(bounded gamma)/d(raw), d(bounded beta)/d(raw)
	};

public:
	TierImpl(const Layout& layout, size_t len) : lo(layout), T(static_cast<long>(len)) {
		for (int i = 0; i < NL; i++) {
			Layer& L = L_[i];
			const int K = KERNEL[i];
			L.wf.assign(K * C * C, 0);
			L.wt = L.wf;
			L.gwf = L.wf;
			L.l1f.assign(C * C, 0);
			L.l1t = L.l1f;
			L.gl1 = L.l1f;
			L.x.assign((pad(i) + T) * C, 0);
			L.hpre.assign(T * C, 0);
			L.dh.assign((std::min(CHUNK, T) + pad(i)) * C, 0);
		}
		hw.assign(HK * C, 0);
		ghw = hw;
		in.assign(T, 0);
		yRaw = in;
		yOut = in;
		dy = in;
		skip.assign((HK - 1 + T) * C, 0);
		dskip = skip;
		dx.assign(std::min(CHUNK, T) * C, 0);
		da = dx;
		tmp = dx;
		abuf = dx;
		cond.assign(lo.D, 0.f);
		dcond = cond;
		hidden.assign(lo.H, 0.f);
		for (int i = 0; i < C; i++) rech[i] = 0;
		for (auto& L : L_)
			for (int i = 0; i < C; i++) {
				L.mix[i] = L.bias[i] = L.l1b[i] = L.gamma[i] = L.beta[i] = 0;
				L.gfac[i] = L.bfac[i] = 1.f;
			}
	}

	size_t length() const override { return static_cast<size_t>(T); }

	void forward(const float* w, const float* audio, const float* knobs, float* y) override {
		load(w);
		runForward(audio, knobs);
		std::copy(yOut.begin(), yOut.end(), y);
	}

	double step(const float* w, const float* audio, const float* knobs, const LossFn& lossFn, float* grad,
	            float* y) override {
		load(w);
		zeroGrad();
		runForward(audio, knobs);
		if (y) std::copy(yOut.begin(), yOut.end(), y);
		const double loss = lossFn(yOut.data(), dy.data());
		runBackward(grad);
		return loss;
	}

private:
	Layer L_[NL];
	Layout lo;
	long T;
	const float* W = nullptr;
	// the model's channel count
	int channels() const {
		if constexpr (PADDED) return lo.C;
		else return C;
	}
	float rech[C]{}, grech[C]{};
	std::vector<float> hw, ghw;
	std::vector<float> cond, dcond, hidden; // [knobs, encoder output], and the encoder's first layer
	float hbias = 0, ghbias = 0, headScale = 1, gscale = 0;
	std::vector<float> in, yRaw, yOut, dy, abuf, skip, dskip, dx, da, tmp;

	void load(const float* w) {
		W = w;
		const int c = channels();
		for (int j = 0; j < c; j++) rech[j] = w[lo.rech + j];
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			const auto& o = lo.l[l];
			const int K = KERNEL[l];
			for (int i = 0; i < c; i++)
				for (int j = 0; j < c; j++) {
					for (int k = 0; k < K; k++) {
						const float v = w[o.conv + static_cast<size_t>(i * c + j) * K + k];
						L.wf[(k * C + j) * C + i] = v;
						L.wt[((K - 1 - k) * C + i) * C + j] = v;
					}
					L.l1f[j * C + i] = L.l1t[i * C + j] = w[o.l1 + i * c + j];
				}
			for (int i = 0; i < c; i++) {
				L.mix[i] = w[o.mix + i];
				L.bias[i] = w[o.convb + i];
				L.l1b[i] = w[o.l1b + i];
			}
		}
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < c; j++) hw[k * C + j] = w[lo.head + j * HK + k];
		hbias = w[lo.head + HK * c];
		headScale = w[lo.total - 1];
	}

	void zeroGrad() {
		std::fill(ghw.begin(), ghw.end(), 0.f);
		ghbias = gscale = 0;
		for (int j = 0; j < C; j++) grech[j] = 0;
		for (auto& L : L_) {
			std::fill(L.gwf.begin(), L.gwf.end(), 0.f);
			std::fill(L.gl1.begin(), L.gl1.end(), 0.f);
			for (int i = 0; i < C; i++) L.gmix[i] = L.gbias[i] = L.gl1b[i] = L.dg[i] = L.db[i] = 0;
		}
	}

	// cond = the knobs, or [knobs, tanh(Linear(silu(Linear(knobs))))] with the encoder
	void encode(const float* knobs) {
		const int P = lo.P, H = lo.H;
		std::copy(knobs, knobs + P, cond.begin());
		for (int r = 0; r < H; r++) {
			float v = W[lo.enc1b + r];
			for (int p = 0; p < P; p++) v += W[lo.enc1 + static_cast<size_t>(r) * P + p] * knobs[p];
			hidden[r] = v;
		}
		for (int r = 0; r < H; r++) {
			float v = W[lo.enc2b + r];
			for (int k = 0; k < H; k++) v += W[lo.enc2 + static_cast<size_t>(r) * H + k] * silu(hidden[k]);
			cond[P + r] = std::tanh(v);
		}
	}

	static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
	static float silu(float x) { return x * sigmoid(x); }

	// FiLM: gamma/beta = Linear(cond)
	void control(const float* knobs) {
		const int D = lo.D, c = channels();
		encode(knobs);
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			for (int r = 0; r < 2 * c; r++) {
				float v = W[lo.l[l].filmb + r];
				for (int p = 0; p < D; p++) v += W[lo.l[l].film + static_cast<size_t>(r) * D + p] * cond[p];
				if (r < c) boundGamma(lo.gammaBound, v, L.gamma[r], L.gfac[r]);
				else boundBeta(lo.betaBound, v, L.beta[r - c], L.bfac[r - c]);
			}
		}
	}

	// from d(loss)/d(cond) back through the encoder
	void encoderGrad(float* out) {
		const int P = lo.P, H = lo.H;
		std::vector<float> d2(H), d1(H, 0.f);
		for (int r = 0; r < H; r++) d2[r] = dcond[P + r] * (1.f - cond[P + r] * cond[P + r]);
		for (int r = 0; r < H; r++) {
			out[lo.enc2b + r] += d2[r];
			for (int k = 0; k < H; k++) {
				out[lo.enc2 + static_cast<size_t>(r) * H + k] += d2[r] * silu(hidden[k]);
				d1[k] += d2[r] * W[lo.enc2 + static_cast<size_t>(r) * H + k];
			}
		}
		for (int k = 0; k < H; k++) {
			const float s = sigmoid(hidden[k]);
			const float d = d1[k] * s * (1.f + hidden[k] * (1.f - s));
			out[lo.enc1b + k] += d;
			for (int p = 0; p < P; p++) out[lo.enc1 + static_cast<size_t>(k) * P + p] += d * cond[p];
		}
	}

	static void filmAct(const float* gm, const float* bt, const float* mix, const float* __restrict in,
	                    float* __restrict hpre, float* __restrict a, float* __restrict sk, long n, float ab) {
		V g[R], b[R], m[R];
		KN::col(g, gm);
		KN::col(b, bt);
		KN::col(m, mix);
		const V slope = KN::set1(SLOPE);
		long t = 0;
		const long vn = ab > 0.f ? 0 : n; // the activation bound has no vector tanh: the scalar tail does it all
		for (; t + S <= vn; t += S) {
			const V x = KN::scal(in + t);
			for (int r = 0; r < R; r++) {
				const long k = t * C + r * VW;
				const V h = KN::load(hpre + k) + m[r] * x;
				KN::store(hpre + k, h);
				V v = h * g[r] + b[r];
				v = v < V{} ? v * slope : v;
				KN::store(a + k, v);
				KN::store(sk + k, KN::load(sk + k) + v);
			}
		}
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				const long k = t * C + c;
				const float h = hpre[k] + mix[c] * in[t];
				hpre[k] = h;
				float v = h * gm[c] + bt[c];
				if (ab > 0.f) v = ab * std::tanh(v / ab); // activation bound, before the LeakyReLU
				v = v < 0.f ? SLOPE * v : v;
				a[k] = v;
				sk[k] += v;
			}
	}

	static void filmBack(const float* gm, const float* __restrict da, const float* __restrict a,
	                     const float* __restrict hpre, const float* __restrict in, float* __restrict dh, float* dg,
	                     float* db, float* gmix, float* gbias, long n, float ab) {
		V g[R];
		KN::col(g, gm);
		V sg[R] = {}, sb[R] = {}, sm[R] = {}, so[R] = {};
		const V slope = KN::set1(SLOPE), one = KN::set1(1.f);
		long t = 0;
		const long vn = ab > 0.f ? 0 : n;
		for (; t + S <= vn; t += S) {
			const V x = KN::scal(in + t);
			for (int r = 0; r < R; r++) {
				const long k = t * C + r * VW;
				const V v = KN::load(da + k) * (KN::load(a + k) < V{} ? slope : one);
				sg[r] += v * KN::load(hpre + k);
				sb[r] += v;
				const V d = v * g[r];
				KN::store(dh + k, d);
				sm[r] += d * x;
				so[r] += d;
			}
		}
		KN::addSum(dg, sg);
		KN::addSum(db, sb);
		KN::addSum(gmix, sm);
		KN::addSum(gbias, so);
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				const long k = t * C + c;
				float v = a[k] < 0.f ? SLOPE * da[k] : da[k];
				if (ab > 0.f) { // the saved output is leaky(AB*tanh(z/AB)); undo the leak to get tanh(z/AB)*AB
					const float q = (a[k] < 0.f ? a[k] / SLOPE : a[k]) / ab;
					v *= 1.f - q * q;
				}
				dg[c] += v * hpre[k];
				db[c] += v;
				const float d = v * gm[c];
				dh[k] = d;
				gmix[c] += d * in[t];
				gbias[c] += d;
			}
	}

	static void reAct(const float* gm, const float* bt, const float* __restrict hpre, float* __restrict a, long n, float ab) {
		V g[R], b[R];
		KN::col(g, gm);
		KN::col(b, bt);
		const V slope = KN::set1(SLOPE);
		long t = 0;
		const long vn = ab > 0.f ? 0 : n;
		for (; t + S <= vn; t += S)
			for (int r = 0; r < R; r++) {
				V v = KN::load(hpre + t * C + r * VW) * g[r] + b[r];
				v = v < V{} ? v * slope : v;
				KN::store(a + t * C + r * VW, v);
			}
		for (; t < n; t++)
			for (int c = 0; c < C; c++) {
				float v = hpre[t * C + c] * gm[c] + bt[c];
				if (ab > 0.f) v = ab * std::tanh(v / ab);
				a[t * C + c] = v < 0.f ? SLOPE * v : v;
			}
	}

	template <int I> void fwdLayer(long c0, long n) {
		static_assert(NL <= prof::MAXL, "raise prof::MAXL");
		Layer& L = L_[I];
		float* h = L.hpre.data() + c0 * C;
		{
			prof::Scope s(&prof::layerNs[I][prof::FWD_CONV]);
			KN::template conv<KERNEL[I]>(h, L.x.data() + c0 * C, DILATION[I], L.wf.data(), L.bias, 0, n);
		}
		{
			prof::Scope s(&prof::layerNs[I][prof::FWD_FILM]);
			filmAct(L.gamma, L.beta, L.mix, in.data() + c0, h, abuf.data(), skip.data() + (HK - 1 + c0) * C, n, lo.actBound);
		}
		if constexpr (I != NL - 1) {
			prof::Scope s(&prof::layerNs[I][prof::FWD_MIX]);
			Layer& next = L_[I + 1];
			float* nx = next.x.data() + (pad(I + 1) + c0) * C;
			float* t = tmp.data();
			KN::template conv<1>(t, abuf.data(), 0, L.l1f.data(), L.l1b, 0, n);
			const float* xi = L.x.data() + (pad(I) + c0) * C;
			for (long k = 0; k < n * C; k++) nx[k] = xi[k] + t[k];
		}
	}

	template <int I> void bwdLayer(long c0, long n) {
		Layer& L = L_[I];
		{
			prof::Scope s(&prof::layerNs[I][prof::BWD_FILM]);
			reAct(L.gamma, L.beta, L.hpre.data() + c0 * C, abuf.data(), n, lo.actBound);
		}
		const float* ds = dskip.data() + (HK - 1 + c0) * C;
		const float* dap = ds;
		if constexpr (I != NL - 1) {
			prof::Scope s(&prof::layerNs[I][prof::BWD_MIX]);
			KN::template conv<1>(da.data(), dx.data(), 0, L.l1t.data(), ds, 1, n);
			KN::template corr<1>(L.gl1.data(), dx.data(), abuf.data(), 0, n);
			V acc[R] = {};
			long t = 0;
			for (; t + S <= n; t += S)
				for (int r = 0; r < R; r++) acc[r] += KN::load(dx.data() + t * C + r * VW);
			KN::addSum(L.gl1b, acc);
			for (; t < n; t++)
				for (int c = 0; c < C; c++) L.gl1b[c] += dx[t * C + c];
			dap = da.data();
		}
		// dh[0] corresponds to sample c0: slide the lookahead of the later chunk up
		float* dh = L.dh.data();
		if (c0 + n < T) std::memmove(dh + n * C, dh, static_cast<size_t>(pad(I)) * C * sizeof(float));
		else std::fill(L.dh.begin(), L.dh.end(), 0.f);
		{
			prof::Scope s(&prof::layerNs[I][prof::BWD_FILM]);
			filmBack(L.gamma, dap, abuf.data(), L.hpre.data() + c0 * C, in.data() + c0, dh, L.dg, L.db, L.gmix,
			         L.gbias, n, lo.actBound);
		}
		prof::Scope s(&prof::layerNs[I][prof::BWD_CONV]);
		KN::template corr<KERNEL[I]>(L.gwf.data(), dh, L.x.data() + c0 * C, DILATION[I], n);
		KN::template conv<KERNEL[I]>(dx.data(), dh, DILATION[I], L.wt.data(), dx.data(), 1, n);
	}

	template <size_t... I> void fwdAll(long c0, long n, std::index_sequence<I...>) { (fwdLayer<I>(c0, n), ...); }
	template <size_t... I> void bwdAll(long c0, long n, std::index_sequence<I...>) { (bwdLayer<NL - 1 - I>(c0, n), ...); }

	void runForward(const float* audio, const float* knobs) {
		control(knobs);
		std::copy(audio, audio + T, in.data());
		std::fill(skip.begin(), skip.end(), 0.f);
		const long CH = std::min(CHUNK, T);
		float* x0 = L_[0].x.data() + pad(0) * C;
		for (long c0 = 0; c0 < T; c0 += CH) {
			const long n = std::min(CH, T - c0);
			for (long t = c0; t < c0 + n; t++)
				for (int c = 0; c < C; c++) x0[t * C + c] = rech[c] * in[t];
			fwdAll(c0, n, std::make_index_sequence<NL>{});
		}
		for (long t = 0; t < T; t++) {
			float acc[C] = {0};
			const float* sk = skip.data() + t * C;
			for (int k = 0; k < HK; k++)
				for (int c = 0; c < C; c++) acc[c] += hw[k * C + c] * sk[k * C + c];
			float p = hbias;
			for (int c = 0; c < C; c++) p += acc[c];
			yRaw[t] = p;
			yOut[t] = p * headScale;
		}
	}

	void runBackward(float* grad) {
		for (long t = 0; t < T; t++) {
			gscale += dy[t] * yRaw[t];
			dy[t] *= headScale;
		}
		std::fill(dskip.begin(), dskip.end(), 0.f);
		for (long c0 = 0; c0 < T; c0 += CHUNK) {
			const long n = std::min(CHUNK, T - c0);
			float gw[HK * C] = {0}, gb = 0;
			for (long t = c0; t < c0 + n; t++) {
				const float d = dy[t];
				gb += d;
				float* ds = dskip.data() + t * C;
				const float* sk = skip.data() + t * C;
				for (int k = 0; k < HK * C; k++) {
					ds[k] += hw[k] * d;
					gw[k] += sk[k] * d;
				}
			}
			for (int k = 0; k < HK * C; k++) ghw[k] += gw[k];
			ghbias += gb;
		}
		const long CH = std::min(CHUNK, T);
		for (long c0 = (T - 1) / CH * CH; c0 >= 0; c0 -= CH) {
			const long n = std::min(CH, T - c0);
			std::fill(dx.begin(), dx.begin() + n * C, 0.f);
			bwdAll(c0, n, std::make_index_sequence<NL>{});
			float s[C] = {0};
			for (long t = 0; t < n; t++)
				for (int c = 0; c < C; c++) s[c] += dx[t * C + c] * in[c0 + t];
			for (int c = 0; c < C; c++) grech[c] += s[c];
		}
		addGrad(grad);
	}

	void addGrad(float* out) {
		const int D = lo.D, c = channels();
		std::fill(dcond.begin(), dcond.end(), 0.f);
		out[lo.total - 1] += gscale;
		for (int j = 0; j < c; j++) out[lo.rech + j] += grech[j];
		for (int l = 0; l < NL; l++) {
			Layer& L = L_[l];
			const auto& o = lo.l[l];
			const int K = KERNEL[l];
			for (int i = 0; i < c; i++)
				for (int j = 0; j < c; j++) {
					for (int k = 0; k < K; k++)
						out[o.conv + static_cast<size_t>(i * c + j) * K + k] += L.gwf[(k * C + j) * C + i];
					out[o.l1 + i * c + j] += L.gl1[j * C + i];
				}
			for (int i = 0; i < c; i++) {
				out[o.mix + i] += L.gmix[i];
				out[o.convb + i] += L.gbias[i];
				out[o.l1b + i] += L.gl1b[i];
			}
			for (int r = 0; r < 2 * c; r++) {
				const float d = r < c ? L.dg[r] * L.gfac[r] : L.db[r - c] * L.bfac[r - c];
				out[o.filmb + r] += d;
				const size_t row = o.film + static_cast<size_t>(r) * D;
				for (int p = 0; p < D; p++) out[row + p] += d * cond[p];
				if (lo.H)
					for (int p = 0; p < D; p++) dcond[p] += d * W[row + p];
			}
		}
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < c; j++) out[lo.head + j * HK + k] += ghw[k * C + j];
		out[lo.head + HK * c] += ghbias;
		if (lo.H) encoderGrad(out);
	}
};

