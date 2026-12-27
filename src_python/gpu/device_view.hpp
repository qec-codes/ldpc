// gpu/device_view.hpp
//
// Borrow a caller's device array through the CUDA Array Interface. Read the
// descriptor exactly once and keep its producer alive.
//
// This fragment is included inside namespace ldpc_py. It rejects DLPack, dtype
// conversions, device copies and host fallbacks.

struct CudaArrayBytes {
  nb::object owner;
  ldpc::gpu::DeviceByteView view;
  size_t rows = 0;
  CudaArrayBytes(nb::object value, size_t width, bool writable) : owner(std::move(value)) {
    // hasattr() would evaluate a property once before the actual import. A
    // producer may return a fresh allocation/stream descriptor on every access.
    PyObject* descriptor = PyObject_GetAttrString(owner.ptr(), "__cuda_array_interface__");
    if (!descriptor) {
      if (!PyErr_ExceptionMatches(PyExc_AttributeError)) throw nb::python_error();
      PyErr_Clear();
      throw_value_error("device batch requires CUDA Array Interface v3");
    }
    const auto d = nb::cast<nb::dict>(nb::steal<nb::object>(descriptor));
    if (!d.contains("version") || nb::cast<int>(d["version"]) != 3)
      throw_value_error("device batch requires CUDA Array Interface v3");
    if (!d.contains("typestr") || nb::cast<std::string>(d["typestr"]) != "|u1")
      throw_value_error("device batch dtype must be uint8 (|u1)");
    if (d.contains("mask") && !d["mask"].is_none())
      throw_value_error("masked CUDA device arrays are not supported");
    const auto shape = nb::cast<nb::tuple>(d["shape"]);
    if (shape.size() != 2) throw_value_error("device batch must be two-dimensional");
    const auto row_count = nb::cast<int64_t>(shape[0]), columns = nb::cast<int64_t>(shape[1]);
    if (row_count < 0 || columns < 0 || size_t(columns) != width)
      throw_value_error("CUDA device batch shape mismatch");
    rows = size_t(row_count);
    if (width && rows > std::numeric_limits<size_t>::max() / width)
      throw_value_error("CUDA device batch size overflow");
    view.bytes = rows * width;
    if (d.contains("strides") && !d["strides"].is_none()) {
      const auto strides = nb::cast<nb::tuple>(d["strides"]);
      if (strides.size() != 2) throw_value_error("CUDA device batch strides must have two entries");
      if (view.bytes && ((width > 1 && nb::cast<int64_t>(strides[1]) != 1) ||
                        (rows > 1 && nb::cast<int64_t>(strides[0]) != int64_t(width))))
        throw_value_error("CUDA device batch must be C-contiguous");
    }
    const auto data = nb::cast<nb::tuple>(d["data"]);
    if (data.size() != 2) throw_value_error("CUDA device array data must be (pointer, read_only)");
    view.address = nb::cast<std::uintptr_t>(data[0]);
    if (writable && nb::cast<bool>(data[1]))
      throw_value_error("CUDA device output must be writable");
    if (d.contains("stream") && !d["stream"].is_none()) {
      view.ready_stream = nb::cast<std::uintptr_t>(d["stream"]);
      if (!view.ready_stream) throw_value_error("CUDA Array Interface stream 0 is ambiguous; use None, 1 or 2");
    }
  }
};
