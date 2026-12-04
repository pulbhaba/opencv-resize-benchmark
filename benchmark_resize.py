#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare CPU and OpenCL-backed OpenCV image resizing."""

from __future__ import annotations

import time

import cv2
import numpy as np
import psutil


IMAGE_WIDTH = 4000
IMAGE_HEIGHT = 3000
OUTPUT_SIZE = (1024, 768)  # OpenCV uses (width, height).
ITERATIONS = 100


def opencl_device_name() -> str:
    """Return OpenCV's default OpenCL device name, if exposed by this build."""
    try:
        device_api = cv2.ocl.Device
        device = device_api.getDefault()
        return device.name()
    except (AttributeError, cv2.error):
        # Some OpenCV builds expose the same wrapper as a module-level helper.
        try:
            return cv2.ocl.Device_getDefault().name()
        except (AttributeError, cv2.error):
            return "(device name unavailable)"


def measure(
    label: str,
    operation,
    iterations: int,
    process: psutil.Process,
    finalize=None,
):
    """Time repeated operations and sample this process's CPU utilization."""
    process.cpu_percent(None)  # Prime psutil's non-blocking CPU measurement.
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    if finalize is not None:
        finalize()
    elapsed = time.perf_counter() - start
    cpu_percent = process.cpu_percent(None)
    return {
        "label": label,
        "elapsed": elapsed,
        "average_ms": elapsed * 1000.0 / iterations,
        "cpu_percent": cpu_percent,
    }


def print_results(rows) -> None:
    headers = ("Test", "Total time (s)", "Average (ms/image)", "Process CPU (%)")
    print("\n" + " | ".join(f"{header:>20}" for header in headers))
    print("-+-".join("-" * 20 for _ in headers))
    for row in rows:
        if row is None:
            continue
        print(
            f"{row['label']:>20} | {row['elapsed']:>20.3f} | "
            f"{row['average_ms']:>20.3f} | {row['cpu_percent']:>20.1f}"
        )


def main() -> None:
    have_opencl = cv2.ocl.haveOpenCL()
    print(f"OpenCL available: {have_opencl}")

    # Request OpenCL even if unavailable; useOpenCL() reports whether it became active.
    cv2.ocl.setUseOpenCL(True)
    use_opencl = cv2.ocl.useOpenCL()
    print(f"OpenCL enabled:   {use_opencl}")
    if use_opencl:
        print(f"OpenCL device:    {opencl_device_name()}")
    else:
        print("OpenCL device:    unavailable (UMat may fall back to CPU)")

    print(
        f"\nCreating synthetic {IMAGE_WIDTH}x{IMAGE_HEIGHT} RGB uint8 image..."
    )
    rng = np.random.default_rng(42)
    image = rng.integers(
        0, 256, size=(IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8
    )
    process = psutil.Process()

    cpu_resize = lambda: cv2.resize(image, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    print("Warming up CPU resize...")
    cpu_resize()

    gpu_image = None
    if use_opencl:
        print("Warming up OpenCL/UMat resize (including first-use compilation)...")
        gpu_image = cv2.UMat(image)
        cv2.resize(gpu_image, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR).get()

        print("Warming up UMat upload + resize + download...")
        cv2.resize(
            cv2.UMat(image), OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR
        ).get()

    print(f"\nBenchmarking {ITERATIONS} resizes to {OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}...")
    cpu_result = measure("CPU / NumPy", cpu_resize, ITERATIONS, process)

    gpu_result = None
    transfer_result = None
    if use_opencl:
        # The source stays resident in UMat. Download the final result while the
        # timer is running so the measurement waits for queued OpenCL work to finish.
        last_output = [None]

        def resize_resident():
            last_output[0] = cv2.resize(
                gpu_image, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR
            )

        gpu_result = measure(
            "GPU / UMat",
            resize_resident,
            ITERATIONS,
            process,
            finalize=lambda: last_output[0].get(),
        )

        def resize_with_transfers():
            uploaded = cv2.UMat(image)
            cv2.resize(
                uploaded, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR
            ).get()

        transfer_result = measure(
            "UMat + transfers",
            resize_with_transfers,
            ITERATIONS,
            process,
        )

    print_results([cpu_result, gpu_result, transfer_result])
    if not use_opencl:
        print("GPU tests skipped because OpenCL is not active in this OpenCV build.")
    print(
        "\nProcess CPU is the host-side utilization reported by psutil; it does not "
        "measure GPU utilization. The UMat row includes a final download to wait "
        "for GPU work, while the transfer row uploads and downloads every image."
    )


if __name__ == "__main__":
    main()
