import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import PcbInspector


def main() -> None:
    inspector = PcbInspector("configs/pcb1.yaml")

    good_paths = sorted(Path("data/processed/pcb1/test/good").iterdir())[:15]
    bad_paths = sorted(Path("data/processed/pcb1/test/bad").iterdir())[:15]
    image_paths = good_paths + bad_paths
    if len(image_paths) < 30:
        raise RuntimeError(f"Expected 30 test images, found {len(image_paths)}")

    payloads = [p.read_bytes() for p in image_paths]

    # Warm-up call (ignored in latency stats)
    inspector.predict(payloads[0], mode="sensitive")

    latencies_ms: list[float] = []
    for data in payloads:
        t0 = time.perf_counter()
        inspector.predict(data, mode="sensitive")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    print(f"Benchmarked {len(arr)} images (after 1 warm-up call):")
    print(f"  mean:   {arr.mean():.2f} ms")
    print(f"  median: {np.median(arr):.2f} ms")
    print(f"  p95:    {np.percentile(arr, 95):.2f} ms")


if __name__ == "__main__":
    main()
