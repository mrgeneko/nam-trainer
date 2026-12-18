// SPDX-License-Identifier: MIT
// Channel-major ([channel][time]) tier; used on x86. Included by model.cpp inside its anonymous namespace.
// C is the kernel width. With PADDED the model has fewer channels (lo.C): the extra ones get zero weights and stay
// zero, which computes exactly the narrower model.
template <int C, bool PADDED> class TierImpl final : public Tier {
	using KN = KernP<C>;
	static constexpr int HK = HEAD_KERNEL;
	static constexpr int pad(int i) { return (KERNEL[i] - 1) * DILATION[i]; }

	struct Layer {
		// weights in kernel layout: wf[k][j][i], wt[k][i][j] (tap order reversed); gradients in wf layout
		std::vector<float> wf, wt, gwf, l1f, l1t, gl1, x, hpre, dh;
		float mix[C]{}, gmix[C]{}, bias[C]{}, gbias[C]{}, l1b[C]{}, gl1b[C]{}, gamma[C]{}, beta[C]{}, dg[C]{}, db[C]{};
	};

public:
	TierImpl(const Layout& layout, size_t len)
	    : lo(layout), T(static_cast<long>(len)), CHs(std::min(CHUNK, static_cast<long>(len))), Sk(HK - 1 + static_cast<long>(len)) {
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
			L.dh.assign((CHs + pad(i)) * C, 0);
		}
		hw.assign(HK * C, 0);
		ghw = hw;
		in.assign(T, 0);
		yRaw = in;
		yOut = in;
		dy = in;
		skip.assign((HK - 1 + T) * C, 0);
		dskip = skip;
		dx.assign(CHs * C, 0);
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
	long T, CHs, Sk; // length, chunk plane stride, skip plane stride
	long Tx(int i) const { return pad(i) + T; }
	long DHs(int i) const { return CHs + pad(i); }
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
			for (int j = 0; j < c; j++) hw[j * HK + k] = w[lo.head + j * HK + k];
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
				if (r < c) L.gamma[r] = v;
				else L.beta[r - c] = v;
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

	// all per-channel passes run over planes: p[c * stride + t]
	void filmAct(const float* gm, const float* bt, const float* mix, const float* in_, float* hpre, float* a,
	             float* sk, long n) const {
		for (int c = 0; c < C; c++) {
			const float g = gm[c], b = bt[c], m = mix[c];
			float* __restrict hp = hpre + c * T;
			float* __restrict ap = a + c * CHs;
			float* __restrict sp = sk + c * Sk;
			const float* __restrict ip = in_;
			for (long t = 0; t < n; t++) {
				const float h = hp[t] + m * ip[t];
				hp[t] = h;
				float v = h * g + b;
				v = v < 0.f ? SLOPE * v : v;
				ap[t] = v;
				sp[t] += v;
			}
		}
	}

	// da is [C][das]; dh is [C][DHs]
	void filmBack(const float* gm, const float* da_, long das, const float* a, const float* hpre, const float* in_,
	              float* dh, long dhs, float* dg, float* db, float* gmix, float* gbias, long n) const {
		for (int c = 0; c < C; c++) {
			const float g = gm[c];
			const float* __restrict dp = da_ + c * das;
			const float* __restrict ap = a + c * CHs;
			const float* __restrict hp = hpre + c * T;
			const float* __restrict ip = in_;
			float* __restrict o = dh + c * dhs;
			float sg = 0, sb = 0, sm = 0;
			for (long t = 0; t < n; t++) {
				const float v = ap[t] < 0.f ? SLOPE * dp[t] : dp[t];
				sg += v * hp[t];
				sb += v;
				const float d = v * g;
				o[t] = d;
				sm += d * ip[t];
			}
			dg[c] += sg;
			db[c] += sb;
			gmix[c] += sm;
			gbias[c] += sb * g;
		}
	}

	void reAct(const float* gm, const float* bt, const float* hpre, float* a, long n) const {
		for (int c = 0; c < C; c++) {
			const float g = gm[c], b = bt[c];
			const float* __restrict hp = hpre + c * T;
			float* __restrict ap = a + c * CHs;
			for (long t = 0; t < n; t++) {
				const float v = hp[t] * g + b;
				ap[t] = v < 0.f ? SLOPE * v : v;
			}
		}
	}

	template <int I> void fwdLayer(long c0, long n) {
		static_assert(NL <= prof::MAXL, "raise prof::MAXL");
		Layer& L = L_[I];
		float* h = L.hpre.data() + c0;
		{
			prof::Scope s(&prof::layerNs[I][prof::FWD_CONV]);
			KN::template conv<KERNEL[I]>(h, T, L.x.data() + c0, Tx(I), DILATION[I], L.wf.data(), L.bias, nullptr, 0, n);
		}
		{
			prof::Scope s(&prof::layerNs[I][prof::FWD_FILM]);
			filmAct(L.gamma, L.beta, L.mix, in.data() + c0, h, abuf.data(), skip.data() + (HK - 1 + c0), n);
		}
		if constexpr (I != NL - 1) {
			prof::Scope s(&prof::layerNs[I][prof::FWD_MIX]);
			Layer& next = L_[I + 1];
			float* nx = next.x.data() + pad(I + 1) + c0;
			float* t = tmp.data();
			KN::template conv<1>(t, CHs, abuf.data(), CHs, 0, L.l1f.data(), L.l1b, nullptr, 0, n);
			const float* xi = L.x.data() + pad(I) + c0;
			for (int c = 0; c < C; c++) {
				float* __restrict o = nx + c * Tx(I + 1);
				const float* __restrict a = xi + c * Tx(I);
				const float* __restrict b = t + c * CHs;
				for (long k = 0; k < n; k++) o[k] = a[k] + b[k];
			}
		}
	}

	template <int I> void bwdLayer(long c0, long n) {
		Layer& L = L_[I];
		{
			prof::Scope s(&prof::layerNs[I][prof::BWD_FILM]);
			reAct(L.gamma, L.beta, L.hpre.data() + c0, abuf.data(), n);
		}
		const float* ds = dskip.data() + HK - 1 + c0;
		const float* dap = ds;
		long das = Sk;
		if constexpr (I != NL - 1) {
			prof::Scope s(&prof::layerNs[I][prof::BWD_MIX]);
			KN::template conv<1>(da.data(), CHs, dx.data(), CHs, 0, L.l1t.data(), nullptr, ds, Sk, n);
			KN::template corr<1>(L.gl1.data(), dx.data(), CHs, abuf.data(), CHs, 0, n);
			for (int c = 0; c < C; c++) {
				const float* __restrict p = dx.data() + c * CHs;
				float s = 0;
				for (long t = 0; t < n; t++) s += p[t];
				L.gl1b[c] += s;
			}
			dap = da.data();
			das = CHs;
		}
		// dh[.][0] corresponds to sample c0: slide the lookahead of the later chunk up
		float* dh = L.dh.data();
		const long dhs = DHs(I);
		if (c0 + n < T) {
			for (int c = 0; c < C; c++)
				std::memmove(dh + c * dhs + n, dh + c * dhs, static_cast<size_t>(pad(I)) * sizeof(float));
		} else {
			std::fill(L.dh.begin(), L.dh.end(), 0.f);
		}
		{
			prof::Scope s(&prof::layerNs[I][prof::BWD_FILM]);
			filmBack(L.gamma, dap, das, abuf.data(), L.hpre.data() + c0, in.data() + c0, dh, dhs, L.dg, L.db, L.gmix,
			         L.gbias, n);
		}
		prof::Scope s(&prof::layerNs[I][prof::BWD_CONV]);
		KN::template corr<KERNEL[I]>(L.gwf.data(), dh, dhs, L.x.data() + c0, Tx(I), DILATION[I], n);
		KN::template conv<KERNEL[I]>(dx.data(), CHs, dh, dhs, DILATION[I], L.wt.data(), nullptr, dx.data(), CHs, n);
	}

	template <size_t... I> void fwdAll(long c0, long n, std::index_sequence<I...>) { (fwdLayer<I>(c0, n), ...); }
	template <size_t... I> void bwdAll(long c0, long n, std::index_sequence<I...>) { (bwdLayer<NL - 1 - I>(c0, n), ...); }

	void runForward(const float* audio, const float* knobs) {
		control(knobs);
		std::copy(audio, audio + T, in.data());
		std::fill(skip.begin(), skip.end(), 0.f);
		const long CH = CHs;
		for (long c0 = 0; c0 < T; c0 += CH) {
			const long n = std::min(CH, T - c0);
			for (int c = 0; c < C; c++) {
				float* __restrict x0 = L_[0].x.data() + c * Tx(0) + pad(0) + c0;
				const float r = rech[c];
				for (long t = 0; t < n; t++) x0[t] = r * in[c0 + t];
			}
			fwdAll(c0, n, std::make_index_sequence<NL>{});
		}
		for (long tb = 0; tb < T; tb += CHUNK) {
			const long nb = std::min(CHUNK, T - tb);
			float* __restrict y = yRaw.data() + tb;
			for (long t = 0; t < nb; t++) y[t] = hbias;
			for (int c = 0; c < C; c++)
				for (int k = 0; k < HK; k++) {
					const float w = hw[c * HK + k];
					const float* __restrict sk = skip.data() + c * Sk + tb + k;
					for (long t = 0; t < nb; t++) y[t] += w * sk[t];
				}
			for (long t = 0; t < nb; t++) yOut[tb + t] = y[t] * headScale;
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
			const float* __restrict d = dy.data() + c0;
			float gb = 0;
			for (long t = 0; t < n; t++) gb += d[t];
			for (int c = 0; c < C; c++)
				for (int k = 0; k < HK; k++) {
					const float w = hw[c * HK + k];
					float* __restrict ds = dskip.data() + c * Sk + c0 + k;
					const float* __restrict sk = skip.data() + c * Sk + c0 + k;
					float g = 0;
					for (long t = 0; t < n; t++) {
						ds[t] += w * d[t];
						g += sk[t] * d[t];
					}
					ghw[c * HK + k] += g;
				}
			ghbias += gb;
		}
		const long CH = CHs;
		for (long c0 = (T - 1) / CH * CH; c0 >= 0; c0 -= CH) {
			const long n = std::min(CH, T - c0);
			std::fill(dx.begin(), dx.end(), 0.f);
			bwdAll(c0, n, std::make_index_sequence<NL>{});
			for (int c = 0; c < C; c++) {
				const float* __restrict p = dx.data() + c * CHs;
				float s = 0;
				for (long t = 0; t < n; t++) s += p[t] * in[c0 + t];
				grech[c] += s;
			}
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
				const float d = r < c ? L.dg[r] : L.db[r - c];
				out[o.filmb + r] += d;
				const size_t row = o.film + static_cast<size_t>(r) * D;
				for (int p = 0; p < D; p++) out[row + p] += d * cond[p];
				if (lo.H)
					for (int p = 0; p < D; p++) dcond[p] += d * W[row + p];
			}
		}
		for (int k = 0; k < HK; k++)
			for (int j = 0; j < c; j++) out[lo.head + j * HK + k] += ghw[j * HK + k];
		out[lo.head + HK * c] += ghbias;
		if (lo.H) encoderGrad(out);
	}
};

