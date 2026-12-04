# OpenCV CPU vs. OpenCL Resize Benchmark

A standalone benchmark comparing batch image resizing with OpenCV's standard
CPU path and its OpenCL-backed `cv2.UMat` path. It creates a synthetic 4000 ×
3000 RGB `uint8` image in memory, so no input files are needed.

## Requirements

- Python 3.9 or newer
- `opencv-python`
- `numpy`
- `psutil`
- An OpenCV build with OpenCL support for GPU measurements

Install the Python dependencies and run the script:

```sh
python -m pip install -r requirements.txt
python benchmark_resize.py
```

The script prints OpenCL availability and enabled state, then the default
OpenCL device name. It warms up CPU and GPU paths before timing 100 resizes to
1024 × 768. The results include:

- CPU resize from a NumPy array
- UMat resize with the input uploaded once; the final output download is timed
  to ensure queued GPU work has completed
- UMat upload, resize, and output download on every iteration

The CPU column reports host process utilization from `psutil`; it does not
report GPU utilization. If OpenCL is unavailable or cannot be enabled, the
script reports this and skips the UMat measurements instead of presenting a
CPU fallback as GPU performance.

## Example run

Measured on 2026-12-04 with the default 4000 × 3000 synthetic image and 100
resizes to 1024 × 768:

| Test | Total time (s) | Average (ms/image) | Process CPU (%) |
| --- | ---: | ---: | ---: |
| CPU / NumPy | 0.435 | 4.349 | 709.6 |
| GPU / UMat | Skipped | — | — |
| UMat + transfers | Skipped | — | — |

OpenCL was unavailable and remained disabled in this run, so the UMat results
were skipped. These numbers are a CPU-only example; they do not measure Intel
UHD GPU performance.

Environment: Intel Core i7-8550U (8 logical CPUs), Python 3.12.3, OpenCV 5.1.0,
NumPy 2.5.5, and psutil 7.2.2. Results vary by hardware and OpenCV build.

## License

Licensed under the GNU General Public License, version 3 only. See [LICENSE](LICENSE).
