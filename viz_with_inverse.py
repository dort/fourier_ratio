
import numpy as np
import matplotlib.pyplot as plt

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


def analyze_signal(f, name):
    """Compute FR and visualize signal and its spectrum."""
    f_hat = np.fft.fft(f)
    fr = fourier_ratio(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))

    axes[0].plot(np.real(f)[:min(200, len(f))])
    axes[0].set_title(f"{name}\n(time domain, first 200 samples)")
    axes[0].set_xlabel("n")

    axes[1].plot(np.abs(f_hat)[:len(f)//2])
    axes[1].set_title(f"|F̂| (frequency domain)\nFR = {fr:.2f}")
    axes[1].set_xlabel("frequency")

    plt.tight_layout()
    plt.savefig(f"{name.lower().replace(' ', '_')}.png", dpi=100)
    plt.close()

    return fr


def analyze_signal_roundtrip(f, name):
    """
    Compute FFT, then inverse FFT to reconstruct the signal.
    Visualizes all three stages: original, frequency domain, and reconstructed.
    """
    f_hat = np.fft.fft(f)
    f_reconstructed = np.fft.ifft(f_hat)
    fr = fourier_ratio(f)

    reconstruction_error = np.max(np.abs(f - f_reconstructed))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3))

    # Original signal
    axes[0].plot(np.real(f)[:min(200, len(f))])
    axes[0].set_title(f"{name}\n(original signal)")
    axes[0].set_xlabel("n")
    axes[0].set_ylabel("amplitude")

    # Frequency domain
    axes[1].plot(np.abs(f_hat)[:len(f)//2])
    axes[1].set_title(f"|F̂| (frequency domain)\nFR = {fr:.2f}")
    axes[1].set_xlabel("frequency")
    axes[1].set_ylabel("|F̂|")

    # Reconstructed signal
    axes[2].plot(np.real(f_reconstructed)[:min(200, len(f))])
    axes[2].set_title(f"Reconstructed (IFFT)\nmax error = {reconstruction_error:.2e}")
    axes[2].set_xlabel("n")
    axes[2].set_ylabel("amplitude")

    plt.tight_layout()
    plt.savefig(f"{name.lower().replace(' ', '_')}_roundtrip.png", dpi=100)
    plt.close()

    return f_reconstructed, reconstruction_error


def demo_fourier_ratio():
    """Demonstrate FR on various signal types."""
    N = 1024
    t = np.arange(N)

    signals = {
        "Constant": np.ones(N),
        "Single Sinusoid": np.sin(2 * np.pi * 10 * t / N),
        "Multiple Sinusoids": sum(np.sin(2 * np.pi * k * t / N) for k in [5, 20, 50, 120]),
        "Random Noise": np.random.randn(N),
        "Sparse Spikes": np.where(np.isin(t, [100, 300, 500, 700]), 1.0, 0.0),
    }

    print(f"{'Signal':<25} {'FR':>10} {'FR/√N':>10}")
    print("-" * 47)

    for name, signal in signals.items():
        fr = analyze_signal(signal, name)
        print(f"{name:<25} {fr:>10.2f} {fr/np.sqrt(N):>10.2%}")


def demo_roundtrip():
    """Demonstrate FFT -> IFFT reconstruction on various signal types."""
    N = 1024
    t = np.arange(N)

    signals = {
        "Constant": np.ones(N),
        "Single Sinusoid": np.sin(2 * np.pi * 10 * t / N),
        "Multiple Sinusoids": sum(np.sin(2 * np.pi * k * t / N) for k in [5, 20, 50, 120]),
        "Random Noise": np.random.randn(N),
        "Sparse Spikes": np.where(np.isin(t, [100, 300, 500, 700]), 1.0, 0.0),
    }

    print(f"\n{'Signal':<25} {'Max Reconstruction Error':>25}")
    print("-" * 52)

    for name, signal in signals.items():
        _, error = analyze_signal_roundtrip(signal, name)
        print(f"{name:<25} {error:>25.2e}")


if __name__ == "__main__":
    demo_fourier_ratio()
    demo_roundtrip()
