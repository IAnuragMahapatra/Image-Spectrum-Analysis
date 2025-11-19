"""
Advanced Image Spectrum Analysis and Reconstruction
====================================================
This script performs Fast Fourier Transform (FFT) analysis on images, applies frequency
band filtering, reconstructs images from filtered components, and evaluates reconstruction quality.

Author: Image Processing Analysis Tool
Date: 2025-11-19
"""

import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim

warnings.filterwarnings("ignore")

# ============================================================================
# CONSTANTS AND CONFIGURATION
# ============================================================================
INPUT_IMAGE_PATH = "input_image.jpg"
LOW_PASS_RADIUS_PERCENT = 0.05  # 5% of image height
HIGH_PASS_RADIUS_PERCENT = 0.15  # 15% of image height


# ============================================================================
# MATHEMATICAL DOCUMENTATION
# ============================================================================
"""
DISCRETE FOURIER TRANSFORM (DFT) - 2D Formula:
F(u, v) = Σ(x=0 to M-1) Σ(y=0 to N-1) f(x, y) * exp[-j*2π*(ux/M + vy/N)]

Where:
- f(x, y) is the input image of size M × N
- F(u, v) is the frequency domain representation
- u, v are frequency domain coordinates
- j is the imaginary unit (√-1)

INVERSE DISCRETE FOURIER TRANSFORM (IDFT):
f(x, y) = (1/MN) * Σ(u=0 to M-1) Σ(v=0 to N-1) F(u, v) * exp[j*2π*(ux/M + vy/N)]

MAGNITUDE SPECTRUM:
|F(u, v)| = √[Re[F(u, v)]² + Im[F(u, v)]²]

PHASE SPECTRUM:
φ(u, v) = arctan(Im[F(u, v)] / Re[F(u, v)])

MEAN SQUARED ERROR (MSE):
MSE = (1/MN) * Σ(x=0 to M-1) Σ(y=0 to N-1) [f(x, y) - f̂(x, y)]²

Where f̂(x, y) is the reconstructed image.

PEAK SIGNAL-TO-NOISE RATIO (PSNR):
PSNR = 10 * log₁₀(MAX²/MSE) [dB]

Where MAX is the maximum possible pixel value (255 for 8-bit images).
"""


# ============================================================================
# STEP 1: INPUT AND PREPROCESSING
# ============================================================================
def load_and_preprocess_image(image_path):
    """
    Load an image in grayscale and normalize to [0, 1] range.

    Args:
        image_path (str): Path to the input image

    Returns:
        tuple: (normalized_image, original_uint8_image)
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    img_normalized = img.astype(np.float64) / 255.0

    return img_normalized, img


# ============================================================================
# STEP 2: FFT AND SPECTRUM ANALYSIS
# ============================================================================
def compute_fft_spectrum(image):
    """
    Compute 2D FFT and extract magnitude and phase spectra.

    Args:
        image (ndarray): Normalized grayscale image [0, 1]

    Returns:
        tuple: (fft_shifted, magnitude_spectrum, phase_spectrum, log_magnitude)
    """
    fft = np.fft.fft2(image)
    fft_shifted = np.fft.fftshift(fft)
    magnitude_spectrum = np.abs(fft_shifted)
    phase_spectrum = np.angle(fft_shifted)
    log_magnitude = np.log1p(magnitude_spectrum)

    return fft_shifted, magnitude_spectrum, phase_spectrum, log_magnitude


# ============================================================================
# STEP 3: FILTER DESIGN (IDEAL FILTERS)
# ============================================================================
def create_frequency_filters(shape, d_low_percent, d_high_percent):
    """
    Create three ideal frequency filters: Low-Pass, Mid-Pass, and High-Pass.

    The filters are binary masks where:
    - LPF: passes frequencies within radius D_L from center
    - HPF: passes frequencies outside radius D_H from center
    - MPF: passes frequencies between D_L and D_H (annulus)

    The sum LPF + MPF + HPF = 1.0 everywhere (complete partition).

    Args:
        shape (tuple): Image shape (M, N)
        d_low_percent (float): Low-pass cutoff as percentage of image height
        d_high_percent (float): High-pass cutoff as percentage of image height

    Returns:
        tuple: (lpf, mpf, hpf) - three binary filter masks
    """
    M, N = shape
    center_x, center_y = M // 2, N // 2

    D_L = d_low_percent * M
    D_H = d_high_percent * M

    x = np.arange(M) - center_x
    y = np.arange(N) - center_y
    X, Y = np.meshgrid(y, x)

    distance = np.sqrt(X**2 + Y**2)

    lpf = (distance <= D_L).astype(np.float64)
    hpf = (distance > D_H).astype(np.float64)
    mpf = ((distance > D_L) & (distance <= D_H)).astype(np.float64)

    filter_sum = lpf + mpf + hpf
    assert np.allclose(filter_sum, 1.0), "Filter masks do not sum to 1.0"

    return lpf, mpf, hpf


# ============================================================================
# STEP 4: FREQUENCY DECONSTRUCTION AND FILTERING
# ============================================================================
def apply_frequency_filters(fft_shifted, lpf, mpf, hpf):
    """
    Apply frequency filters to decompose spectrum into three bands.

    Args:
        fft_shifted (ndarray): Centered FFT spectrum
        lpf, mpf, hpf (ndarray): Filter masks

    Returns:
        tuple: (F_low, F_mid, F_high) - filtered frequency components
    """
    F_low = fft_shifted * lpf
    F_mid = fft_shifted * mpf
    F_high = fft_shifted * hpf

    return F_low, F_mid, F_high


# ============================================================================
# STEP 5: IMAGE RECONSTRUCTION
# ============================================================================
def reconstruct_image(fft_components):
    """
    Reconstruct image from frequency components using IFFT.

    Formula: f(x, y) = IFFT[F(u, v)]

    Args:
        fft_components (ndarray): Combined frequency components (centered)

    Returns:
        ndarray: Reconstructed image in [0, 255] range (uint8)
    """
    fft_unshifted = np.fft.ifftshift(fft_components)
    reconstructed = np.fft.ifft2(fft_unshifted)
    reconstructed_real = np.real(reconstructed)
    reconstructed_scaled = np.clip(reconstructed_real * 255.0, 0, 255).astype(np.uint8)

    return reconstructed_scaled


def generate_all_reconstructions(F_low, F_mid, F_high):
    """
    Generate all 7 reconstruction cases.

    Returns:
        dict: Dictionary mapping case names to reconstructed images
    """
    reconstructions = {}

    reconstructions["Full (Control)"] = reconstruct_image(F_low + F_mid + F_high)
    reconstructions["Low + Mid"] = reconstruct_image(F_low + F_mid)
    reconstructions["Low + High"] = reconstruct_image(F_low + F_high)
    reconstructions["Mid + High"] = reconstruct_image(F_mid + F_high)
    reconstructions["Low Only"] = reconstruct_image(F_low)
    reconstructions["Mid Only"] = reconstruct_image(F_mid)
    reconstructions["High Only"] = reconstruct_image(F_high)

    return reconstructions


# ============================================================================
# STEP 6: QUANTITATIVE EVALUATION
# ============================================================================
def calculate_mse(original, reconstructed):
    """
    Calculate Mean Squared Error.

    MSE = (1/MN) * Σ[f(x,y) - f̂(x,y)]²
    """
    return np.mean(
        (original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2
    )


def calculate_psnr(original, reconstructed):
    """
    Calculate Peak Signal-to-Noise Ratio in dB.

    PSNR = 10 * log₁₀(MAX²/MSE)
    """
    mse = calculate_mse(original, reconstructed)
    if mse == 0:
        return float("inf")

    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel**2) / mse)
    return psnr


def calculate_ssim(original, reconstructed):
    """
    Calculate Structural Similarity Index Measure.
    """
    return ssim(original, reconstructed, data_range=255)


def evaluate_reconstructions(original_img, reconstructions):
    """
    Evaluate all partial reconstructions against the original image.

    Returns:
        dict: Evaluation metrics for each reconstruction
    """
    results = {}

    for name, recon_img in reconstructions.items():
        if name == "Full (Control)":
            continue

        mse = calculate_mse(original_img, recon_img)
        psnr = calculate_psnr(original_img, recon_img)
        ssim_score = calculate_ssim(original_img, recon_img)

        results[name] = {"MSE": mse, "PSNR": psnr, "SSIM": ssim_score}

    return results


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def visualize_spectrum(original_img, log_magnitude):
    """
    Visualize original image and its log-scaled magnitude spectrum.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(original_img, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(log_magnitude, cmap="gray")
    axes[1].set_title("Log-Scaled Magnitude Spectrum (Centered)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("spectrum_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()


def visualize_filters(lpf, mpf, hpf):
    """
    Visualize the three frequency filter masks.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(lpf, cmap="gray")
    axes[0].set_title("Low-Pass Filter (LPF)")
    axes[0].axis("off")

    axes[1].imshow(mpf, cmap="gray")
    axes[1].set_title("Mid-Pass Filter (MPF)")
    axes[1].axis("off")

    axes[2].imshow(hpf, cmap="gray")
    axes[2].set_title("High-Pass Filter (HPF)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("frequency_filters.png", dpi=150, bbox_inches="tight")
    plt.show()


def visualize_reconstructions(reconstructions, evaluation_results):
    """
    Visualize all 7 reconstructed images in a grid with evaluation metrics.
    """
    fig = plt.figure(figsize=(20, 11))

    reconstruction_order = [
        "Full (Control)",
        "Low + Mid",
        "Low + High",
        "Mid + High",
        "Low Only",
        "Mid Only",
        "High Only",
    ]

    for idx, name in enumerate(reconstruction_order):
        ax = plt.subplot(2, 4, idx + 1)
        ax.imshow(reconstructions[name], cmap="gray")

        if name in evaluation_results:
            metrics = evaluation_results[name]
            title = f"{name}\nMSE: {metrics['MSE']:.2f}\nPSNR: {metrics['PSNR']:.2f} dB\nSSIM: {metrics['SSIM']:.4f}"
        else:
            title = name

        ax.set_title(title, fontsize=11, pad=8)
        ax.axis("off")

    ax_table = plt.subplot(2, 4, 8)
    ax_table.axis("off")

    table_data = [["Reconstruction", "MSE     ", "PSNR ", "SSIM  "]]
    for name in reconstruction_order[1:]:
        if name in evaluation_results:
            metrics = evaluation_results[name]
            table_data.append(
                [
                    name,
                    f"{metrics['MSE']:.2f}",
                    f"{metrics['PSNR']:.2f}",
                    f"{metrics['SSIM']:.4f}",
                ]
            )

    headers = table_data[0]
    total_length = sum(len(h) for h in headers)
    col_widths = [len(h) / total_length for h in headers]

    table = ax_table.table(
        cellText=table_data,
        cellLoc="left",
        loc="center",
        colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    for i in range(4):
        table[(0, i)].set_facecolor("#4CAF50")
        table[(0, i)].set_text_props(weight="bold", color="white")

    plt.subplots_adjust(
        top=0.94, bottom=0.05, left=0.05, right=0.95, hspace=0.35, wspace=0.25
    )

    fig.text(
        0.5,
        0.02,
        "Image Reconstruction from Frequency Bands",
        ha="center",
        fontsize=16,
        fontweight="bold",
    )

    plt.savefig("reconstruction_results.png", dpi=150, bbox_inches="tight")
    plt.show()


def print_evaluation_table(evaluation_results):
    """
    Print evaluation metrics in a formatted table to console.
    """
    print("\n" + "=" * 80)
    print("QUANTITATIVE EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Reconstruction':<20} {'MSE':<15} {'PSNR (dB)':<15} {'SSIM':<10}")
    print("-" * 80)

    for name, metrics in evaluation_results.items():
        print(
            f"{name:<20} {metrics['MSE']:<15.2f} {metrics['PSNR']:<15.2f} {metrics['SSIM']:<10.4f}"
        )

    print("=" * 80 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main execution function that orchestrates the entire analysis pipeline.
    """
    print("=" * 80)
    print("ADVANCED IMAGE SPECTRUM ANALYSIS AND RECONSTRUCTION")
    print("=" * 80)

    print("\n[Step 1] Loading and preprocessing image...")
    img_normalized, img_original = load_and_preprocess_image(INPUT_IMAGE_PATH)
    print(f"Image loaded: {img_original.shape[0]}x{img_original.shape[1]} pixels")

    print("\n[Step 2] Computing FFT and spectrum analysis...")
    fft_shifted, magnitude_spectrum, phase_spectrum, log_magnitude = (
        compute_fft_spectrum(img_normalized)
    )
    print("FFT computation complete")

    visualize_spectrum(img_original, log_magnitude)

    print("\n[Step 3] Designing ideal frequency filters...")
    lpf, mpf, hpf = create_frequency_filters(
        img_normalized.shape, LOW_PASS_RADIUS_PERCENT, HIGH_PASS_RADIUS_PERCENT
    )
    print(
        f"Filters created: D_L={LOW_PASS_RADIUS_PERCENT * 100}%, D_H={HIGH_PASS_RADIUS_PERCENT * 100}%"
    )

    visualize_filters(lpf, mpf, hpf)

    print("\n[Step 4] Applying frequency filters...")
    F_low, F_mid, F_high = apply_frequency_filters(fft_shifted, lpf, mpf, hpf)
    print("Frequency decomposition complete")

    print("\n[Step 5] Reconstructing images from frequency bands...")
    reconstructions = generate_all_reconstructions(F_low, F_mid, F_high)
    print(f"Generated {len(reconstructions)} reconstructions")

    print("\n[Step 6] Evaluating reconstruction quality...")
    evaluation_results = evaluate_reconstructions(img_original, reconstructions)
    print_evaluation_table(evaluation_results)

    print("\n[Step 7] Generating final visualization...")
    visualize_reconstructions(reconstructions, evaluation_results)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - spectrum_analysis.png")
    print("  - frequency_filters.png")
    print("  - reconstruction_results.png")
    print("\n")


if __name__ == "__main__":
    main()
