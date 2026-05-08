import os
import re
import glob
import matplotlib.pyplot as plt
import numpy as np

def parse_logs(output_dir):
    """Extracts average master gather and worker compute times from a specific run."""
    master_log = os.path.join(output_dir, "master_logs.txt")
    
    m_gather = []
    pattern_master = re.compile(r"MPI Gather: ([\d\.]+)s")
    if os.path.exists(master_log):
        with open(master_log, "r") as f:
            for line in f:
                match = pattern_master.search(line)
                if match: m_gather.append(float(match.group(1)))

    w_kernel = []
    pattern_worker = re.compile(r"Kernel\+Copy: ([\d\.]+)s")
    worker_logs = glob.glob(os.path.join(output_dir, "worker_*_logs.txt"))
    for w_log in worker_logs:
        with open(w_log, "r") as f:
            for line in f:
                match = pattern_worker.search(line)
                if match: w_kernel.append(float(match.group(1)))

    avg_m_sync = np.mean(m_gather) if m_gather else 0
    avg_w_comp = np.mean(w_kernel) if w_kernel else 0
    return avg_m_sync, avg_w_comp

def plot_hpc_comparison(hpc_root="./hpc_output"):
    folders = glob.glob(os.path.join(hpc_root, "workers_*"))
    results = []

    for folder in folders:
        match = re.search(r"workers_(\d+)", folder)
        if match:
            n_workers = int(match.group(1))
            output_path = os.path.join(folder, "output")
            sync_time, compute_time = parse_logs(output_path)
            if sync_time > 0 or compute_time > 0:
                results.append({
                    'n': n_workers,
                    'sync': sync_time,
                    'compute': compute_time,
                    'total': sync_time + compute_time
                })

    results.sort(key=lambda x: x['n'])
    n_workers = [r['n'] for r in results]
    total_times = [r['total'] for r in results]
    compute_times = [r['compute'] for r in results]
    sync_times = [r['sync'] for r in results]

    if not results:
        print("No results found to compare.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(n_workers, total_times, marker='o', linewidth=2, color='black', label="Total Step Time")
    plt.plot(n_workers, compute_times, marker='s', linestyle='--', label="GPU Compute Time")
    plt.xlabel("Number of Workers", fontsize=12)
    plt.ylabel("Seconds", fontsize=12)
    plt.title("Scaling Performance: Execution Time per Step", fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(hpc_root, "scaling_time_per_step.png"))
    plt.close()

    t1 = total_times[0]
    efficiency = [t1 / (r['n'] * r['total']) for r in results]
    
    plt.figure(figsize=(10, 6))
    plt.plot(n_workers, efficiency, marker='D', color='green', linewidth=2)
    plt.axhline(y=1.0, color='r', linestyle=':', label="Ideal Scaling")
    plt.ylim(0, 1.1)
    plt.xlabel("Number of Workers", fontsize=12)
    plt.ylabel("Efficiency Rate (0.0 - 1.0)", fontsize=12)
    plt.title("Parallel Efficiency vs. Worker Count", fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(hpc_root, "parallel_efficiency.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.bar(n_workers, compute_times, label="GPU Compute", color='#28B463')
    plt.bar(n_workers, sync_times, bottom=compute_times, label="MPI/Master Sync", color='#FF5733')
    plt.xlabel("Number of Workers", fontsize=12)
    plt.ylabel("Time per Step (seconds)", fontsize=12)
    plt.title("Compute vs. Communication Overhead", fontweight='bold')
    plt.legend()
    plt.savefig(os.path.join(hpc_root, "compute_comm_breakdown.png"))
    plt.close()

    print(f"HPC comparison plots saved to {hpc_root}")

if __name__ == "__main__":
    plot_hpc_comparison()