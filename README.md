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
resizes to 1024 × 768. OpenCV reported OpenCL available and enabled, using the
Intel UHD Graphics 620:

| Test | Total time (s) | Average (ms/image) | Process CPU (%) |
| --- | ---: | ---: | ---: |
| CPU / NumPy | 0.511 | 5.114 | 553.0 |
| GPU / UMat | 0.158 | 1.580 | 176.8 |
| UMat + transfers | 5.698 | 56.977 | 104.1 |

The resident UMat run uploads the source before timing and downloads the final
result once to synchronize. The transfer-inclusive run uploads and downloads
each iteration. These timings are specific to this machine and workload; the
process CPU percentage is host-side utilization, not GPU utilization.

Environment: Intel Core i7-8550U (8 logical CPUs), Intel OpenCL driver 23.43.027642,
Linux kernel 6.14.0-37-generic, Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.5, and
psutil 7.2.2. Results vary by hardware, driver, and OpenCV build.

For a proposed PyOpenCL package that uses shared virtual memory on this GPU,
see [the design note](docs/intel-uhd-opencl-design.md).

## License

Licensed under the GNU General Public License, version 3 only. See [LICENSE](LICENSE).
