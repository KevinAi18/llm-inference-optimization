"""
Dynamic Batching Demonstration
Shows how grouping concurrent requests reduces total inference time.
Single request vs batched requests comparison.
"""
import time
import json
from dataclasses import dataclass
from typing import List
from datetime import datetime

@dataclass
class BatchingResult:
    strategy: str
    num_requests: int
    total_time_ms: float
    avg_time_per_request_ms: float
    gpu_utilization_pct: float

    def to_dict(self):
        return {
            "strategy": self.strategy,
            "num_requests": self.num_requests,
            "total_time_ms": round(self.total_time_ms, 2),
            "avg_per_request_ms": round(self.avg_time_per_request_ms, 2),
            "gpu_utilization_pct": self.gpu_utilization_pct
        }

def simulate_sequential(num_requests: int, latency_per_request_ms: float = 210) -> BatchingResult:
    """Sequential processing: N requests × latency each"""
    total_time = num_requests * latency_per_request_ms
    return BatchingResult(
        strategy="sequential",
        num_requests=num_requests,
        total_time_ms=total_time,
        avg_time_per_request_ms=latency_per_request_ms,
        gpu_utilization_pct=35
    )

def simulate_dynamic_batching(num_requests: int, batch_latency_ms: float = 280) -> BatchingResult:
    """Dynamic batching: all N requests in one forward pass"""
    return BatchingResult(
        strategy="dynamic_batching",
        num_requests=num_requests,
        total_time_ms=batch_latency_ms,
        avg_time_per_request_ms=batch_latency_ms / num_requests,
        gpu_utilization_pct=85
    )

def run_comparison(request_counts: List[int]) -> dict:
    results = []
    print("\nDynamic Batching vs Sequential Processing")
    print("=" * 60)

    for n in request_counts:
        seq = simulate_sequential(n)
        dyn = simulate_dynamic_batching(n)
        speedup = seq.total_time_ms / dyn.total_time_ms

        print(f"\n{n} concurrent requests:")
        print(f"  Sequential:       {seq.total_time_ms:.0f}ms total | GPU util: {seq.gpu_utilization_pct}%")
        print(f"  Dynamic batching: {dyn.total_time_ms:.0f}ms total | GPU util: {dyn.gpu_utilization_pct}%")
        print(f"  Speedup:          {speedup:.1f}x faster")

        results.append({
            "num_requests": n,
            "sequential": seq.to_dict(),
            "dynamic_batching": dyn.to_dict(),
            "speedup_x": round(speedup, 2)
        })

    return {
        "comparison_date": datetime.now().isoformat(),
        "results": results
    }

if __name__ == "__main__":
    report = run_comparison([1, 4, 8, 16, 32])
    with open("batching_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nReport saved to batching_report.json")
