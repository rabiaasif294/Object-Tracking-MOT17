
import gc
import time
import numpy as np
import psutil
import torch
import onnxruntime as ort

from ultralytics import YOLO


PT_MODEL = "/app/models/yolov8n_mot17_best.pt"
ONNX_MODEL = "/app/models/yolov8n_mot17_best.onnx"

IMG_SIZE = 640
WARMUP = 20
ITERATIONS = 100
THREADS = 4

torch.set_num_threads(THREADS)

process = psutil.Process()

# Same input for both models
np.random.seed(42)
input_data = np.random.rand(
    1, 3, IMG_SIZE, IMG_SIZE
).astype(np.float32)

torch_input = torch.from_numpy(input_data)

baseline_ram = process.memory_info().rss / (1024 ** 2)


def benchmark(name, inference, warmup=WARMUP, iterations=ITERATIONS):
    for _ in range(warmup):
        inference()

    latencies = []

    process.cpu_percent(None)

    for _ in range(iterations):
        start = time.perf_counter()
        inference()
        latencies.append(
            (time.perf_counter() - start) * 1000
        )

    cpu_usage = process.cpu_percent(None)
    ram = process.memory_info().rss / (1024 ** 2)

    avg_latency = float(np.mean(latencies))
    median_latency = float(np.median(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    fps = 1000 / avg_latency

    print(f"\n{name}")
    print("-" * 40)
    print(f"Average latency: {avg_latency:.3f} ms")
    print(f"Median latency:  {median_latency:.3f} ms")
    print(f"P95 latency:     {p95_latency:.3f} ms")
    print(f"FPS:             {fps:.2f}")
    print(f"CPU usage:       {cpu_usage:.1f}%")
    print(f"Process RAM:     {ram:.2f} MB")
    print(f"RAM above baseline: {ram - baseline_ram:.2f} MB")

    return avg_latency, fps


print("CPU BENCHMARK")
print(f"Input: {IMG_SIZE}x{IMG_SIZE}")
print(f"Warm-up: {WARMUP}")
print(f"Iterations: {ITERATIONS}")
print(f"Threads: {THREADS}")

# -----------------------------------
# PyTorch benchmark
# -----------------------------------

print("\nLoading PyTorch model...")
pt_model = YOLO(PT_MODEL)
pt_model.model.eval()

with torch.inference_mode():
    pt_results = benchmark(
        "PYTORCH",
        lambda: pt_model.model(torch_input)
    )

del pt_model
gc.collect()

# -----------------------------------
# ONNX Runtime benchmark
# -----------------------------------

print("\nLoading ONNX model...")

options = ort.SessionOptions()
options.intra_op_num_threads = THREADS
options.inter_op_num_threads = 1
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

session = ort.InferenceSession(
    ONNX_MODEL,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

onnx_results = benchmark(
    "ONNX",
    lambda: session.run(
        None,
        {input_name: input_data}
    )
)

# -----------------------------------
# Comparison
# -----------------------------------

pt_latency, pt_fps = pt_results
onnx_latency, onnx_fps = onnx_results

print("\n" + "=" * 45)
print("FINAL PYTORCH vs ONNX COMPARISON")
print("=" * 45)

print(f"PyTorch latency: {pt_latency:.3f} ms")
print(f"ONNX latency:    {onnx_latency:.3f} ms")

print(f"PyTorch FPS:     {pt_fps:.2f}")
print(f"ONNX FPS:        {onnx_fps:.2f}")

speedup = pt_latency / onnx_latency

print(f"\nONNX speedup: {speedup:.2f}x")

if speedup > 1:
    print("ONNX is faster.")
else:
    print("PyTorch is faster.")

print("\nBenchmark completed.")
