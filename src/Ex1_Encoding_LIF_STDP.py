# %% [markdown]
# # SNN Lab – CS2311 – Exercise 1: Encoding – LIF – STDP
#
# **Course:** Selected Topics in Computer Science (CS2311) – Spiking Neural Networks lab
# **Student:** `CH_ID` (replace with your name / student ID)
#
# In this exercise we build, step by step, the three basic building blocks of a
# Spiking Neural Network (SNN):
#
# | Part | Block | What we implement |
# |------|-------|-------------------|
# | 1 | **Encoding** | continuous signal → spike train (Poisson *rate* coding, + a *temporal / latency* coding for comparison) |
# | 2 | **LIF neuron** | a `LIFNeuron` class, simulated with a step current; membrane potential + spikes are plotted |
# | 3 | **STDP** | a function that updates a synaptic weight from pre/post spike times (LTP / LTD) and visualises the weight changes |
#
# Only `numpy` and `matplotlib` are needed. All random numbers use a fixed seed so
# that every run gives the same figures.

# %%
# ---- Imports & global settings -------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=2311)      # one reproducible random generator
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# %% [markdown]
# ---
# ## Part 1 – Encoding: continuous signal → spike train
#
# SNNs communicate with **spikes** (binary events in time), so any real-valued
# input (pixel intensity, audio sample, sensor reading…) must first be *encoded*.
#
# ### 1.1 Rate coding (Poisson)
# The **information is carried by the firing rate**: the larger the value, the more
# spikes per second. Steps:
#
# 1. Normalise the signal to `[0, 1]`.
# 2. Map it to an instantaneous firing rate  `r(t) = x(t) · r_max`  (Hz).
# 3. Discretise time in bins of width `dt`. In every bin emit a spike with
#    probability `p = r(t)·dt` (a *Bernoulli* approximation of a **Poisson process**,
#    valid when `r·dt << 1`).
#
# ### 1.2 Temporal (latency) coding
# The **information is carried by *when* the spike happens**: a strong input fires
# *early*, a weak one fires *late*; each input value produces only one spike
# (time-to-first-spike). We implement it as well, because the exercise allows
# "Poisson / temporal spike train".

# %%
def normalize(signal):
    """Linearly rescale a signal to the range [0, 1]."""
    signal = np.asarray(signal, dtype=float)
    lo, hi = signal.min(), signal.max()
    return (signal - lo) / (hi - lo + 1e-12)


def rate_encode(signal, max_rate=100.0, dt=1e-3, rng=rng):
    """
    Poisson (Bernoulli-per-bin) RATE coding.

    Parameters
    ----------
    signal   : 1-D array, continuous input (any range, it is normalised here)
    max_rate : firing rate [Hz] that corresponds to the maximum of the signal
    dt       : time-step [s]; every sample of `signal` is one time bin
    rng      : numpy random Generator (for reproducibility)

    Returns
    -------
    spikes : 1-D array of 0/1, same length as `signal` (1 = spike in that bin)
    """
    x = normalize(signal)                    # step 1: values in [0, 1]
    rate = x * max_rate                      # step 2: firing rate in Hz
    p_spike = rate * dt                      # step 3: spike probability per bin
    return (rng.random(x.shape) < p_spike).astype(np.int8)


def latency_encode(signal, T=100, threshold=None):
    """
    TEMPORAL (time-to-first-spike / latency) coding for a *vector* of values.

    Each value x in [0,1] gives ONE spike at time  t = round((1 - x) * (T-1)).
    Large values -> early spikes, small values -> late spikes.
    If `threshold` is given, values <= threshold are considered silent (no spike).

    Returns
    -------
    spikes : array of shape (T, len(signal)) with 0/1 entries (time x neuron)
    """
    x = normalize(signal)
    spikes = np.zeros((T, x.size), dtype=np.int8)
    t_first = np.round((1.0 - x) * (T - 1)).astype(int)
    active = np.ones(x.size, bool) if threshold is None else (x > threshold)
    spikes[t_first[active], np.flatnonzero(active)] = 1
    return spikes


# %% [markdown]
# ### 1.3 Demo on two test signals
# * a **sine wave** (smooth, deterministic),
# * a **random signal** (low-pass filtered noise).
#
# The raster below shows `N` independent encodings of the same signal. If rate
# coding works, the spikes should be dense where the signal is high and sparse where
# it is low, and the *average rate across trials* must follow the signal.

# %%
dt = 1e-3                                   # 1 ms time step
T_ms = 1000                                 # 1 second of simulation
t = np.arange(T_ms) * dt                    # time axis [s]

# Signal A: sine wave (2 Hz, shifted so it is positive after normalisation)
sine = np.sin(2 * np.pi * 2 * t)

# Signal B: smooth random signal (white noise smoothed with a moving average)
noise = rng.standard_normal(T_ms)
kernel = np.ones(80) / 80
rand_sig = np.convolve(noise, kernel, mode="same")

signals = {"Sine wave (2 Hz)": sine, "Smooth random signal": rand_sig}

n_trials = 30                               # number of repeated encodings (raster rows)
fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
for col, (name, sig) in enumerate(signals.items()):
    # (a) the continuous signal
    axes[0, col].plot(t, normalize(sig), color="tab:blue")
    axes[0, col].set_title(name)
    axes[0, col].set_ylabel("normalised\nsignal")

    # (b) raster plot of n_trials Poisson spike trains
    trains = np.array([rate_encode(sig, max_rate=100, dt=dt) for _ in range(n_trials)])
    for k in range(n_trials):
        spike_t = t[trains[k] == 1]
        axes[1, col].vlines(spike_t, k + 0.1, k + 0.9, color="k", lw=0.6)
    axes[1, col].set_ylabel("trial")

    # (c) decoded rate: average over trials, smoothed with a 50 ms window
    win = np.ones(50) / 50
    est_rate = np.convolve(trains.mean(axis=0) / dt, win, mode="same")   # Hz
    axes[2, col].plot(t, est_rate, label="estimated rate (Hz)", color="tab:red")
    axes[2, col].plot(t, normalize(sig) * 100, "--", color="tab:blue", label="target rate")
    axes[2, col].set_ylabel("rate [Hz]")
    axes[2, col].set_xlabel("time [s]")
    axes[2, col].legend(loc="upper right")
    corr = np.corrcoef(est_rate[50:-50], normalize(sig)[50:-50])[0, 1]
    print(f"{name:25s}: mean spikes/trial = {trains.sum(1).mean():.1f}, "
          f"corr(decoded rate, signal) = {corr:.3f}")
plt.suptitle("Poisson rate coding of a continuous signal", y=1.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Observation.** The decoded firing rate follows the original signal (correlation
# close to 1). A *single* trial is noisy (Poisson variability); the signal can be
# recovered accurately only when averaging over many trials, over a time window, or
# over a population of neurons. This is the usual trade-off of rate coding:
# **simple and robust, but slow and spike-hungry**.
#
# Next, the temporal (latency) code. We encode 50 values (the sine wave sampled at
# 50 points) with exactly **one spike per neuron**.

# %%
values = np.sin(np.linspace(0, 2 * np.pi, 50))          # 50 input values
lat = latency_encode(values, T=100)                      # shape (100, 50)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(normalize(values), "o-", ms=3)
ax[0].set_title("Input values (normalised)")
ax[0].set_xlabel("neuron index"); ax[0].set_ylabel("value")

t_idx, n_idx = np.nonzero(lat)
ax[1].scatter(t_idx, n_idx, s=10, c="k")
ax[1].set_title("Latency coding: 1 spike per neuron (large value = early spike)")
ax[1].set_xlabel("time step"); ax[1].set_ylabel("neuron index")
plt.tight_layout(); plt.show()
print("Total spikes with latency coding :", lat.sum(), "(50 neurons x 1 spike)")
print("Rate coding of the same 50 values over 1 s each (max 100 Hz) would give about",
      int(normalize(values).sum() * 100 * 1.0), "spikes -> ~50x more than latency coding")

# %% [markdown]
# **Observation.** Latency coding is far sparser (one spike per value) and fast
# (the information is available as soon as the first spike arrives), but it is
# sensitive to timing noise. In Exercise 2 we use **rate coding**, as required.
#
# ---
# ## Part 2 – Leaky Integrate-and-Fire (LIF) neuron
#
# The membrane potential `V` of a LIF neuron obeys
#
# $$\tau_m \frac{dV}{dt} = -(V - V_{rest}) + R\,I(t)$$
#
# * The term `-(V - V_rest)` is the **leak** – `V` decays back to rest with time constant `τ_m`.
# * `R·I(t)` is the **input drive** (integration).
# * When `V ≥ V_th` the neuron **fires a spike**, `V` is **reset** to `V_reset`, and
#   the neuron is silent for a **refractory period** `t_ref`.
#
# We use the **forward-Euler** discretisation with step `dt`:
#
# $$V[t+1] = V[t] + \frac{dt}{\tau_m}\Big(-(V[t]-V_{rest}) + R\,I[t]\Big)$$
#
# **Analytic check.** For a constant current the steady-state potential is
# `V_inf = V_rest + R·I`. The neuron can only fire if `V_inf > V_th`, i.e. if
# `I > I_rheobase = (V_th − V_rest)/R`. With the parameters below,
# `I_rheobase = 15 mV / 10 MΩ = 1.5 nA`.

# %%
class LIFNeuron:
    """
    Leaky Integrate-and-Fire neuron (forward-Euler simulation).

    Units: time [ms], potential [mV], resistance [MOhm], current [nA]
           (mV / MOhm = nA, so R*I is directly in mV).
    """

    def __init__(self, tau_m=10.0, v_rest=-65.0, v_reset=-70.0, v_th=-50.0,
                 R=10.0, t_ref=2.0, dt=0.1):
        self.tau_m, self.v_rest, self.v_reset = tau_m, v_rest, v_reset
        self.v_th, self.R, self.t_ref, self.dt = v_th, R, t_ref, dt
        self.reset()

    def reset(self):
        """Put the neuron back to its resting state."""
        self.v = self.v_rest          # membrane potential
        self.ref_left = 0.0           # remaining refractory time [ms]

    def step(self, i_in):
        """Advance the neuron by one time-step `dt` with input current `i_in` [nA].
        Returns (v, spiked)."""
        spiked = False
        if self.ref_left > 0:                       # refractory: V is clamped
            self.ref_left -= self.dt
            self.v = self.v_reset
        else:
            # Euler update of  tau * dV/dt = -(V - V_rest) + R*I
            dv = (-(self.v - self.v_rest) + self.R * i_in) * self.dt / self.tau_m
            self.v += dv
            if self.v >= self.v_th:                 # threshold crossing -> spike
                spiked = True
                self.v = self.v_reset               # reset
                self.ref_left = self.t_ref          # start refractory period
        return self.v, spiked

    def kick(self, dv):
        """Instantaneous synaptic input: add `dv` [mV] to the membrane potential
        (used for spike-driven input in Part 3.4)."""
        if self.ref_left <= 0:
            self.v += dv

    def simulate(self, current):
        """Simulate a whole current trace (array [nA], one value per dt).
        Returns membrane potential trace V (mV) and the spike times (ms)."""
        self.reset()
        V = np.zeros(len(current))
        spike_times = []
        for k, i_in in enumerate(current):
            v, spiked = self.step(i_in)
            # for display only: draw the spike as a vertical line up to +20 mV
            V[k] = 20.0 if spiked else v
            if spiked:
                spike_times.append(k * self.dt)
        return V, np.array(spike_times)


# %% [markdown]
# ### 2.1 Step-current experiment
# The current is 0 nA for 20 ms, jumps to **2.0 nA** (above the rheobase of 1.5 nA)
# for 100 ms and then returns to 0 nA. We expect:
# 1. `V` stays at rest `-65 mV` before the step,
# 2. after the step `V` charges exponentially toward `V_inf = -65 + 10·2 = -45 mV`,
#    crosses `V_th = -50 mV`, fires, resets, and repeats → a **regular spike train**,
# 3. after the step `V` decays back to rest.

# %%
neuron = LIFNeuron()
dt_ms, T_total = neuron.dt, 150.0
time = np.arange(0, T_total, dt_ms)

I = np.zeros_like(time)
I[(time >= 20) & (time < 120)] = 2.0          # step current: 2 nA between 20 and 120 ms

V, spike_times = neuron.simulate(I)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(time, V, color="tab:blue", label="membrane potential V(t)")
ax1.axhline(neuron.v_th, color="r", ls="--", label=f"threshold ({neuron.v_th} mV)")
ax1.axhline(neuron.v_rest, color="gray", ls=":", label=f"rest ({neuron.v_rest} mV)")
ax1.plot(spike_times, np.full_like(spike_times, 20.0), "v", color="k", label="spike")
ax1.set_ylabel("V [mV]"); ax1.legend(loc="center right")
ax1.set_title("LIF neuron response to a step current")
ax2.plot(time, I, color="tab:green"); ax2.set_ylabel("I [nA]"); ax2.set_xlabel("time [ms]")
plt.tight_layout(); plt.show()

isi = np.diff(spike_times)
print(f"Number of spikes      : {len(spike_times)}")
print(f"First spike at        : {spike_times[0]:.1f} ms")
print(f"Mean inter-spike int. : {isi.mean():.2f} ms  -> rate = {1000/isi.mean():.1f} Hz")

# %% [markdown]
# **Check against theory.** Starting at `V_reset = -70 mV` the time to reach threshold is
# $$t_{spike} = \tau_m \ln\frac{V_{\infty}-V_{reset}}{V_{\infty}-V_{th}} = 10\,\ln\frac{25}{5} \approx 16.1\ \text{ms}$$
# and adding the 2 ms refractory period the inter-spike interval should be ≈ 18.1 ms.
# The simulation above must agree.

# %%
V_inf = neuron.v_rest + neuron.R * 2.0
isi_theory = neuron.tau_m * np.log((V_inf - neuron.v_reset) / (V_inf - neuron.v_th)) + neuron.t_ref
print(f"ISI theory     = {isi_theory:.2f} ms")
print(f"ISI simulation = {isi.mean():.2f} ms")

# %% [markdown]
# ### 2.2 (Bonus) Different current amplitudes – the f–I curve
# A LIF neuron is silent below the rheobase (1.5 nA) and its firing rate grows with
# the current above it. We sweep the amplitude of the step current.

# %%
amps = np.linspace(0, 4, 17)
rates = []
for a in amps:
    cur = np.full_like(time, a)                 # constant current for the whole 150 ms
    _, st = LIFNeuron().simulate(cur)
    rates.append(len(st) / (T_total / 1000.0))  # spikes per second

plt.figure(figsize=(6, 3.5))
plt.plot(amps, rates, "o-")
plt.axvline((neuron.v_th - neuron.v_rest) / neuron.R, color="r", ls="--", label="rheobase 1.5 nA")
plt.xlabel("input current [nA]"); plt.ylabel("firing rate [Hz]")
plt.title("f–I curve of the LIF neuron"); plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# ## Part 3 – Spike-Timing-Dependent Plasticity (STDP)
#
# STDP is a Hebbian learning rule in which the **sign and size of the weight
# change depend on the relative timing** of a pre-synaptic and a post-synaptic spike:
#
# $$\Delta t = t_{post} - t_{pre}$$
#
# $$\Delta w = \begin{cases}
#   +A_+ \, e^{-\Delta t/\tau_+} & \Delta t > 0 \quad (\text{pre before post} \Rightarrow \textbf{LTP, strengthen})\\[4pt]
#   -A_- \, e^{+\Delta t/\tau_-} & \Delta t < 0 \quad (\text{pre after post} \Rightarrow \textbf{LTD, weaken})
# \end{cases}$$
#
# * `A+`, `A-`: maximum amount of potentiation / depression,
# * `τ+`, `τ-`: width of the learning window (typically ≈ 20 ms),
# * after each update the weight is **clipped** to `[w_min, w_max]` (soft bound, keeps the network stable).
#
# We first implement the update for **one pair** of spikes and then apply it to
# **all pairs** of spike trains.

# %%
# ---- STDP parameters (typical values from Bi & Poo / Song et al.) -------------
A_PLUS, A_MINUS = 0.010, 0.012      # LTD slightly larger than LTP -> stable weights
TAU_PLUS, TAU_MINUS = 20.0, 20.0    # ms
W_MIN, W_MAX = 0.0, 1.0


def stdp_update(w, t_pre, t_post, a_plus=A_PLUS, a_minus=A_MINUS,
                tau_plus=TAU_PLUS, tau_minus=TAU_MINUS, w_min=W_MIN, w_max=W_MAX):
    """
    Update the synaptic weight `w` for ONE pre/post spike pairing.

    t_pre, t_post : spike times [ms]
    Returns the new weight, clipped to [w_min, w_max].
    """
    delta_t = t_post - t_pre
    if delta_t > 0:                                   # pre BEFORE post  -> LTP
        dw = a_plus * np.exp(-delta_t / tau_plus)
    elif delta_t < 0:                                 # pre AFTER  post  -> LTD
        dw = -a_minus * np.exp(delta_t / tau_minus)   # (delta_t < 0 -> decaying exp)
    else:                                             # simultaneous: no change
        dw = 0.0
    return float(np.clip(w + dw, w_min, w_max))


def stdp_train(w, pre_times, post_times, **kw):
    """All-to-all pair-based STDP over two spike trains (lists of times, ms).
    Returns the final weight and the weight after every pairing (for plotting)."""
    history = [w]
    for tp in pre_times:
        for tq in post_times:
            w = stdp_update(w, tp, tq, **kw)
            history.append(w)
    return w, np.array(history)


# %% [markdown]
# ### 3.1 The STDP learning window
# Δw as a function of Δt = t_post − t_pre. We compute it with `stdp_update` itself
# (starting from `w = 0.5`) so the plot validates the function.

# %%
dts = np.arange(-100, 101, 1.0)
dws = [stdp_update(0.5, t_pre=0.0, t_post=d) - 0.5 for d in dts]

plt.figure(figsize=(7, 4))
plt.plot(dts[dts < 0], np.array(dws)[dts < 0], color="tab:red", lw=2, label="LTD (post before pre)")
plt.plot(dts[dts > 0], np.array(dws)[dts > 0], color="tab:green", lw=2, label="LTP (pre before post)")
plt.axhline(0, color="k", lw=0.8); plt.axvline(0, color="k", lw=0.8)
plt.xlabel(r"$\Delta t = t_{post} - t_{pre}$ [ms]"); plt.ylabel(r"$\Delta w$")
plt.title("STDP learning window"); plt.legend(); plt.tight_layout(); plt.show()

# unit tests of the two rules
assert stdp_update(0.5, 10, 15) > 0.5, "pre before post must strengthen"
assert stdp_update(0.5, 15, 10) < 0.5, "pre after post must weaken"
print("Unit tests passed: pre->post gives LTP, post->pre gives LTD")

# %% [markdown]
# ### 3.2 Weight changes over multiple spike pairings
# Three experiments, each with 60 pairings and the weight starting at `0.5`:
#
# 1. **Causal pairing** – pre spikes 10 ms *before* post → expect LTP (weight ↑).
# 2. **Anti-causal pairing** – pre spikes 10 ms *after* post → expect LTD (weight ↓).
# 3. **Random pairing** – `Δt` drawn uniformly from [-50, 50] ms → ups and downs that
#    roughly cancel (slightly negative here because `A- > A+`).

# %%
n_pairs = 60
period = 100.0                                  # one pairing every 100 ms
pair_t = np.arange(n_pairs) * period            # reference time of each pairing


def run_pairings(delta_ts, w0=0.5):
    """Apply one pre/post pair per entry of `delta_ts` (Δt = t_post - t_pre)."""
    w, hist = w0, [w0]
    for t0, d in zip(pair_t, delta_ts):
        w = stdp_update(w, t_pre=t0, t_post=t0 + d)
        hist.append(w)
    return np.array(hist)


w_ltp = run_pairings(np.full(n_pairs, +10.0))
w_ltd = run_pairings(np.full(n_pairs, -10.0))
w_rnd = run_pairings(rng.uniform(-50, 50, n_pairs))

plt.figure(figsize=(8, 4))
plt.plot(w_ltp, label="pre → post (Δt=+10 ms): LTP", color="tab:green")
plt.plot(w_ltd, label="post → pre (Δt=−10 ms): LTD", color="tab:red")
plt.plot(w_rnd, label="random Δt ∈ [−50, 50] ms", color="tab:gray")
plt.xlabel("number of spike pairings"); plt.ylabel("synaptic weight w")
plt.title("Weight evolution under repeated STDP pairings"); plt.legend()
plt.tight_layout(); plt.show()
print(f"final weights  LTP: {w_ltp[-1]:.3f}   LTD: {w_ltd[-1]:.3f}   random: {w_rnd[-1]:.3f}")

# %% [markdown]
# ### 3.3 Spike trains version: Poisson spike trains + `stdp_train`
# We now feed *spike trains* (not hand-made pairs) to the STDP function:
# * the **post** train is a 20 Hz Poisson train,
# * the **correlated** pre train fires 5 ms *before* a random 60 % of the post spikes
#   (so the pre neuron helps to cause post spikes),
# * the **uncorrelated** pre train is an independent 20 Hz Poisson train.
#
# For all-to-all pairing only a *nearby* pair is relevant (the window is ≈ 20 ms), the
# far-away pairs add ~0. We expect the correlated synapse to potentiate more than the
# uncorrelated one.

# %%
def poisson_times(rate_hz, T_ms, rng):
    """Spike times [ms] of a Poisson process."""
    n = rng.poisson(rate_hz * T_ms / 1000.0)
    return np.sort(rng.uniform(0, T_ms, n))

T_sim = 2000.0                                          # 2 s
post = poisson_times(20, T_sim, rng)
keep = rng.random(post.size) < 0.6
pre_corr = post[keep] - 5.0 + rng.normal(0, 1.0, keep.sum())   # fires ~5 ms before post
pre_unc = poisson_times(20, T_sim, rng)

w_corr, h_corr = stdp_train(0.5, pre_corr, post)
w_unc, h_unc = stdp_train(0.5, pre_unc, post)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for label, pre, c in [("correlated pre", pre_corr, "tab:green"), ("uncorrelated pre", pre_unc, "tab:gray")]:
    ax[0].vlines(pre, 1.1 if c == "tab:green" else 0.55, 1.9 if c == "tab:green" else 1.35, color=c, lw=0.7)
ax[0].vlines(post, 0.0, 0.45, color="tab:blue", lw=0.7)
ax[0].set_xlim(0, 500); ax[0].set_yticks([0.2, 0.95, 1.5])
ax[0].set_yticklabels(["post", "pre (uncorr.)", "pre (corr.)"]); ax[0].set_xlabel("time [ms]")
ax[0].set_title("First 500 ms of the spike trains")
ax[1].plot(h_corr, color="tab:green", label=f"correlated  (final w={w_corr:.2f})")
ax[1].plot(h_unc, color="tab:gray", label=f"uncorrelated (final w={w_unc:.2f})")
ax[1].set_xlabel("pairing index"); ax[1].set_ylabel("w"); ax[1].legend()
ax[1].set_title("Weight evolution with all-to-all STDP")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3.4 Putting it together: input spikes → LIF neuron → online STDP
# Finally we connect all three blocks. One post-synaptic **LIF neuron** receives **20
# input synapses**. The inputs are spike trains generated with the same Bernoulli/Poisson
# idea as in Part 1: every input has a 5 Hz background rate, and the first 10 inputs
# (the *correlated group*) additionally fire *together* in common volleys (≈ 10 per second).
#
# Each input spike makes the LIF membrane jump by `w · 2.5 mV`, so a volley of the
# correlated group can push the neuron over threshold, while an isolated spike cannot.
#
# For learning we use an **online, trace-based STDP** (every spike leaves an exponentially
# decaying trace, so no spike lists have to be stored):
#
# * on a **pre** spike:  `w ← w − A- · x_post` (LTD, uses the post-synaptic trace)
# * on a **post** spike: `w ← w + A+ · x_pre`  (LTP, uses the pre-synaptic trace)
#
# This is exactly the sum of the pair rules of 3.1 (all-to-all), computed incrementally.
# We expect the correlated inputs (which arrive just *before* post spikes they helped to
# cause) to be potentiated towards `w_max`, while the independent inputs stay around their
# initial value.

# %%
def online_stdp_demo(seed=1, T_total=60000, n_in=20, n_corr=10, kick=2.5,
                     p_bg=0.005, p_volley=0.01, a_p=0.010, a_m=0.0105):
    """Simulate T_total steps of 1 ms. Returns weight history (sampled every 1 s) and #post spikes."""
    r = np.random.default_rng(seed)
    lif = LIFNeuron(tau_m=20.0, v_rest=-65.0, v_reset=-65.0, v_th=-50.0, R=1.0, t_ref=2.0, dt=1.0)
    w = np.full(n_in, 0.5)                          # initial weights
    x_pre = np.zeros(n_in); x_post = 0.0            # STDP traces
    decay = np.exp(-1.0 / 20.0)                     # trace decay per step (tau = 20 ms)
    w_hist, n_post = [w.copy()], 0
    for k in range(1, T_total + 1):
        # --- 1) input spikes (Bernoulli per 1 ms bin = Poisson process)
        p = np.full(n_in, p_bg)                     # 5 Hz background for every input
        if r.random() < p_volley:                   # common event (10 Hz)
            p[:n_corr] = 0.9                        # -> the correlated group fires together
        pre = r.random(n_in) < p
        # --- 2) LIF neuron: weighted input spikes depolarise the membrane
        lif.kick(kick * float(np.dot(w, pre)))
        _, fired = lif.step(0.0)
        # --- 3) online STDP (traces)
        x_pre = x_pre * decay + pre                 # decay then register new pre spikes
        x_post = x_post * decay
        w[pre] -= a_m * x_post                      # LTD: pre spike after recent post spike
        if fired:
            w += a_p * x_pre                        # LTP: post spike after recent pre spikes
            x_post += 1.0
            n_post += 1
        w = np.clip(w, 0.0, 1.0)
        if k % 1000 == 0:
            w_hist.append(w.copy())
    return np.array(w_hist), n_post

w_hist, n_post = online_stdp_demo()
tt = np.arange(len(w_hist))                         # seconds

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for j in range(10):
    ax[0].plot(tt, w_hist[:, j], color="tab:green", alpha=0.7, lw=1, label="correlated inputs" if j == 0 else None)
for j in range(10, 20):
    ax[0].plot(tt, w_hist[:, j], color="tab:gray", alpha=0.7, lw=1, label="independent inputs" if j == 10 else None)
ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("w"); ax[0].legend(); ax[0].set_title("Online STDP learning")
ax[1].bar(np.arange(20), w_hist[-1], color=["tab:green"] * 10 + ["tab:gray"] * 10)
ax[1].set_xlabel("synapse index"); ax[1].set_ylabel("final w"); ax[1].set_title("Final weights")
plt.tight_layout(); plt.show()
print(f"post-synaptic spikes in 60 s: {n_post}  ({n_post/60:.1f} Hz)")
print(f"mean final weight  correlated: {w_hist[-1, :10].mean():.3f}   independent: {w_hist[-1, 10:].mean():.3f}")
assert w_hist[-1, :10].mean() > w_hist[-1, 10:].mean() + 0.2

# %% [markdown]
# **Observation.** The synapses that consistently take part in causing a post-synaptic
# spike (pre *before* post) are strengthened (LTP) up to `w_max`, whereas the synapses
# whose spikes are unrelated to the post-synaptic firing are not systematically
# strengthened – STDP is an unsupervised, local learning rule that **detects temporal
# correlations**.
#
# ---
# ## Summary of Exercise 1
#
# | Block | Result |
# |-------|--------|
# | Encoding | `rate_encode` (Poisson) reproduces the signal's profile in its firing rate; `latency_encode` uses one early/late spike per value |
# | LIF | `LIFNeuron` is silent below the rheobase (1.5 nA) and fires regularly above it; the simulated ISI matches the analytic value |
# | STDP | `stdp_update` strengthens pre→post pairings (LTP) and weakens post→pre pairings (LTD); in the online simulation (input spikes → LIF → STDP) the correlated inputs are potentiated |
