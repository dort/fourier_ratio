import numpy as np


def fourier_ratio(f):
    """
    Compute the Fourier ratio of a signal f.

    FR(f) = ||f_hat||_1 / ||f_hat||_2

    Returns a value in [1, sqrt(N)] where:
    - FR ≈ 1 means highly structured (sparse in frequency)
    - FR ≈ sqrt(N) means random/unstructured
    """
    f_hat = np.fft.fft(f)

    l1_norm = np.sum(np.abs(f_hat))
    l2_norm = np.sqrt(np.sum(np.abs(f_hat)**2))

    return l1_norm / l2_norm


def bi_fourier_ratio(f):
    """
    Compute the bi-Fourier ratio: min(FR(f), FR(f_hat))

    This is invariant under Fourier transform and better
    captures complexity when FFT computation is cheap.
    """
    f_hat = np.fft.fft(f)

    fr_f = fourier_ratio(f)
    fr_f_hat = fourier_ratio(f_hat)

    return min(fr_f, fr_f_hat)


def fourier_ratio_analysis(data, window_size=None):
    """
    Analyze Fourier ratio of real-world time series data.

    Parameters:
    -----------
    data : array-like
        Input time series
    window_size : int, optional
        If provided, compute FR over sliding windows

    Returns:
    --------
    dict with FR statistics
    """
    data = np.array(data, dtype=float)

    # Remove mean (DC component) for cleaner analysis
    data_centered = data - np.mean(data)

    N = len(data)
    fr = fourier_ratio(data_centered)
    fr_bi = bi_fourier_ratio(data_centered)

    result = {
        "N": N,
        "FR": fr,
        "FR_bi": fr_bi,
        "FR_normalized": fr / np.sqrt(N),  # in [0, 1]
        "sqrt_N": np.sqrt(N),
    }

    # Sliding window analysis
    if window_size is not None:
        window_frs = []
        for i in range(0, N - window_size + 1, window_size // 2):
            window = data_centered[i:i + window_size]
            window_frs.append(fourier_ratio(window))
        result["window_FR_mean"] = np.mean(window_frs)
        result["window_FR_std"] = np.std(window_frs)

    return result


if __name__ == "__main__":
    N = 1024

    print("=" * 60)
    print("FOURIER RATIO DEMONSTRATION")
    print("=" * 60)
    print(f"\nSignal length N = {N}")
    print(f"Theoretical bounds: FR ∈ [1, √N] = [1, {np.sqrt(N):.2f}]")
    print()

    # 1. Constant signal (simplest possible)
    constant = np.ones(N)
    print(f"1. Constant signal:        FR = {fourier_ratio(constant):.4f}")

    # 2. Single sinusoid (very structured)
    t = np.arange(N)
    sinusoid = np.sin(2 * np.pi * 10 * t / N)
    print(f"2. Single sinusoid:        FR = {fourier_ratio(sinusoid):.4f}")

    # 3. Sum of a few sinusoids (still structured)
    few_sines = (np.sin(2 * np.pi * 5 * t / N) +
                 np.sin(2 * np.pi * 20 * t / N) +
                 np.sin(2 * np.pi * 50 * t / N))
    print(f"3. Sum of 3 sinusoids:     FR = {fourier_ratio(few_sines):.4f}")

    # 4. Sum of 10 sinusoids
    many_sines = sum(np.sin(2 * np.pi * k * t / N) for k in [3, 7, 15, 23, 42, 67, 89, 101, 150, 200])
    print(f"4. Sum of 10 sinusoids:    FR = {fourier_ratio(many_sines):.4f}")

    # 5. Random noise (unstructured)
    np.random.seed(42)  # for reproducibility
    random_signal = np.random.randn(N)
    print(f"5. Random Gaussian noise:  FR = {fourier_ratio(random_signal):.4f}")

    # 6. Random binary signal
    random_binary = np.random.choice([-1, 1], size=N)
    print(f"6. Random binary (±1):     FR = {fourier_ratio(random_binary):.4f}")

    # 7. Sparse signal in time domain
    sparse = np.zeros(N)
    sparse[::100] = 1  # spike every 100 samples
    print(f"7. Sparse spikes (time):   FR = {fourier_ratio(sparse):.4f}")

    # 8. Indicator of subgroup (Z_p in Z_pq example)
    p, q = 32, 32  # N = 1024 = 32 * 32
    subgroup = np.zeros(N)
    subgroup[::q] = 1  # indicator of qZ_p
    fr_sub = fourier_ratio(subgroup)
    fr_bi_sub = bi_fourier_ratio(subgroup)
    print(f"8. Subgroup indicator:     FR = {fr_sub:.4f}, FR_bi = {fr_bi_sub:.4f}")

    # 9. Chirp signal (frequency varies over time)
    chirp = np.sin(2 * np.pi * (10 + 50 * t / N) * t / N)
    print(f"9. Chirp signal:           FR = {fourier_ratio(chirp):.4f}")

    # 10. Square wave
    square = np.sign(np.sin(2 * np.pi * 8 * t / N))
    print(f"10. Square wave:           FR = {fourier_ratio(square):.4f}")

    print()
    print("=" * 60)
    print("BI-FOURIER RATIO EXAMPLE (Z_p in Z_pq)")
    print("=" * 60)

    # Demonstrate the asymmetry issue
    # Case 1: p large, q small
    N1 = 7 * 151  # = 1057
    p1, q1 = 151, 7
    subgroup1 = np.zeros(N1)
    subgroup1[::q1] = 1
    fr1 = fourier_ratio(subgroup1)
    fr1_hat = fourier_ratio(np.fft.fft(subgroup1))
    print(f"\nCase 1: p={p1}, q={q1}, N={N1}")
    print(f"  FR(f)   = {fr1:.4f}  (≈ √q = {np.sqrt(q1):.4f})")
    print(f"  FR(f̂)  = {fr1_hat:.4f}  (≈ √p = {np.sqrt(p1):.4f})")
    print(f"  FR_bi   = {bi_fourier_ratio(subgroup1):.4f}")

    # Case 2: p small, q large
    N2 = 7 * 151  # = 1057
    p2, q2 = 7, 151
    subgroup2 = np.zeros(N2)
    subgroup2[::q2] = 1
    fr2 = fourier_ratio(subgroup2)
    fr2_hat = fourier_ratio(np.fft.fft(subgroup2))
    print(f"\nCase 2: p={p2}, q={q2}, N={N2}")
    print(f"  FR(f)   = {fr2:.4f}  (≈ √q = {np.sqrt(q2):.4f})")
    print(f"  FR(f̂)  = {fr2_hat:.4f}  (≈ √p = {np.sqrt(p2):.4f})")
    print(f"  FR_bi   = {bi_fourier_ratio(subgroup2):.4f}")

    print("\n  → Both cases have FR_bi ≈ √7 ≈ 2.65, correctly reflecting")
    print("    that both are simple subgroup indicators!")

    print()
    print("=" * 60)
    print("REALISTIC TIME SERIES SIMULATION")
    print("=" * 60)

    N = 2048
    t = np.arange(N)

    # Simulate realistic time series: trend + seasonality + noise
    trend = 0.01 * t
    seasonality = 10 * np.sin(2 * np.pi * t / 365)  # yearly cycle
    weekly = 3 * np.sin(2 * np.pi * t / 7)          # weekly cycle
    noise = np.random.randn(N) * 2

    realistic_signal = trend + seasonality + weekly + noise

    result = fourier_ratio_analysis(realistic_signal, window_size=256)

    print(f"\nSimulated signal: trend + yearly cycle + weekly cycle + noise")
    print(f"  N = {result['N']}")
    print(f"  FR = {result['FR']:.4f}")
    print(f"  FR_bi = {result['FR_bi']:.4f}")
    print(f"  FR/√N = {result['FR_normalized']:.4f} (normalized to [0,1])")
    print(f"  √N = {result['sqrt_N']:.2f}")
    print(f"  Window FR (mean ± std) = {result['window_FR_mean']:.4f} ± {result['window_FR_std']:.4f}")

    print()
    print("=" * 60)
    print("INTERPRETATION GUIDE")
    print("=" * 60)
    print("""
    FR ≈ 1        : Extremely structured (single frequency)
    FR ≈ 1-3      : Highly structured (few frequencies)
    FR ≈ 3-10     : Moderate structure (typical real-world signals)
    FR ≈ √N/2     : Weakly structured
    FR ≈ √N       : Random / white noise
    """)
