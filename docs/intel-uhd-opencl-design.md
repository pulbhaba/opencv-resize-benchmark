# Proposed Intel UHD OpenCL package design

This note describes a possible Python package for keeping image data in
OpenCL-accessible memory across a sequence of operations. It is a design
proposal, not an implemented package.

## Hardware and runtime observed

On the tested machine, `clinfo` reports:

- Device: Intel UHD Graphics 620
- OpenCL device version: OpenCL 3.0 NEO
- Unified memory for host and device: yes
- Shared virtual memory (SVM): coarse-grained buffer sharing
- Intel OpenCL driver: 23.43.027642

This is an integrated GPU with shared system memory. The OpenCL runtime also
exposes host and device access as separate memory roles. Coarse-grained SVM
allows a shared allocation, but host and GPU access must be coordinated at
map/unmap or other synchronization points. The device does not report
fine-grained SVM, so the package should not promise unsynchronized concurrent
access to one array.

References:

- [OpenCL specification](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html)
- [PyOpenCL memory and shared virtual memory](https://documen.tician.de/pyopencl/runtime_memory.html)

## Proposed package interface

Use PyOpenCL for an initial implementation. Keep the public interface small:

```python
with uhd.Device.default() as gpu:
    source = gpu.shared_array((3000, 4000, 3), dtype=np.uint8)

    with source.host_access(write=True) as pixels:
        pixels[:] = decoded_image

    resized = gpu.resize(source, (1024, 768))

    with resized.host_access(read=True) as pixels:
        save_or_copy_result(pixels)
```

The names above are illustrative. The module would own device selection,
OpenCL context and queue creation, SVM allocation, resize kernels, event
ordering, and allocation lifetime. Callers would use a `DeviceArray` and
explicit host-access scopes; they would not manage OpenCL handles or map/unmap
calls themselves.

`shared_array` would allocate an SVM-backed NumPy view. Filling that view from
an existing ordinary NumPy array still copies the pixels into the SVM
allocation. A decoder or producer that can write directly into the shared
view could avoid that extra initialization copy. `resize` would enqueue a GPU
kernel and return another device array. Multiple operations could consume and
produce device arrays before the caller maps the final output.

PyOpenCL supports SVM-backed NumPy arrays and SVM allocators for its array
operations. Coarse-grained SVM still requires mapping and synchronization when
the host accesses data; it does not make ordinary NumPy arrays transparently
GPU-resident. See the [PyOpenCL SVM documentation](https://documen.tician.de/pyopencl/runtime_memory.html).

## Implementation outline

1. Select the UHD 620 by device name and verify its OpenCL and SVM capabilities
   at startup. Report a clear error or use a CPU adapter when the required
   capabilities are unavailable.
2. Implement a bilinear resize kernel for `uint8` RGB images. Keep dimensions,
   strides, and output allocation details inside `DeviceArray`.
3. Make host access a scoped operation that waits for pending device work,
   maps the SVM allocation, and unmaps it when the scope ends.
4. Use a queue-aware memory pool. SVM allocations must not be freed while an
   enqueued kernel may still access them.
5. Add only a small set of image operations that can chain on device arrays;
   avoid converting to NumPy between each operation.

## How to evaluate it

Compare CPU NumPy, the current `cv2.UMat` path, and the SVM-backed path using
both one image and batches of distinct images. Measure upload or initial fill,
kernel execution, synchronization, and output access separately, as well as
the full end-to-end time. Include warm-up, report the selected device, and
verify output pixels against the CPU implementation.

The current benchmark resizes the same image 100 times. Its UMat-resident
result shows the benefit of reusing an input already available to OpenCL; it
does not establish that SVM will improve throughput for a collection of
different files. That must be measured with the actual ingestion and output
path.
