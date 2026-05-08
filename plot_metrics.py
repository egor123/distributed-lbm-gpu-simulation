import os
import re
import glob
import matplotlib.pyplot as plt


def plot_performance_logs(output_dir="./output", save_path="./output/performance_chart.png"):
    master_log = os.path.join(output_dir, "master_logs.txt")
    worker_logs = glob.glob(os.path.join(output_dir, "worker_*_logs.txt"))

    if not os.path.exists(master_log):
        print(
            f"Error: Could not find master log file at {master_log}", flush=True)
        return

    master_steps = []
    master_gather = []
    master_phys = []

    pattern_master = re.compile(
        r"Step (\d+) \| MPI Gather: ([\d\.]+)s \| Reductions: ([\d\.]+)s")

    with open(master_log, "r") as f:
        for line in f:
            match = pattern_master.search(line)
            if match:
                master_steps.append(int(match.group(1)))
                master_gather.append(float(match.group(2)))
                master_phys.append(float(match.group(3)))

    if not master_steps:
        print("No valid log data found in master log", flush=True)
        return

    worker_data = {}
    pattern_worker = re.compile(
        r"Step (\d+) \| Kernel\+Copy: ([\d\.]+)s \| Halo Swap: ([\d\.]+)s \| Gather: ([\d\.]+)s")

    for w_log in worker_logs:
        with open(w_log, "r") as f:
            for line in f:
                match = pattern_worker.search(line)
                if match:
                    step = int(match.group(1))
                    if step not in worker_data:
                        worker_data[step] = {
                            'kernel': [], 'halo': [], 'gather': []}
                    worker_data[step]['kernel'].append(float(match.group(2)))
                    worker_data[step]['halo'].append(float(match.group(3)))
                    worker_data[step]['gather'].append(float(match.group(4)))

    worker_steps = sorted(list(worker_data.keys()))
    avg_kernel = [sum(worker_data[s]['kernel']) /
                  len(worker_data[s]['kernel']) for s in worker_steps]
    avg_halo = [sum(worker_data[s]['halo']) / len(worker_data[s]['halo'])
                for s in worker_steps]
    avg_gather = [sum(worker_data[s]['gather']) /
                  len(worker_data[s]['gather']) for s in worker_steps]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    ax1.plot(master_steps, master_gather,
             label="MPI Gather (Network Sync)", color='#FF5733', linewidth=2)
    ax1.plot(master_steps, master_phys,
             label="Physics Reductions (CPU)", color='#33C1FF', linewidth=2)
    ax1.set_title("Master Node Overhead per Frame",
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel("Execution Time (seconds)", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='upper right', fontsize=11)

    if worker_steps:
        ax2.plot(worker_steps, avg_kernel,
                 label="Kernel + Copy (GPU Compute)", color='#28B463', linewidth=2)
        ax2.plot(worker_steps, avg_halo,
                 label="Halo Swap (MPI Neighbor Sync)", color='#F1C40F', linewidth=2)
        ax2.plot(worker_steps, avg_gather,
                 label="Gather (MPI to Master)", color='#8E44AD', linewidth=2)
        ax2.set_title(
            f"Worker Nodes (Average of {len(worker_logs)}) Performance per Frame", fontsize=14, fontweight='bold')
        ax2.set_xlabel("Simulation Step", fontsize=12)
        ax2.set_ylabel("Execution Time (seconds)", fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.legend(loc='upper right', fontsize=11)
    else:
        ax2.text(0.5, 0.5, 'No worker logs found.',
                 horizontalalignment='center', verticalalignment='center')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Performance chart saved to: {save_path}", flush=True)


if __name__ == "__main__":
    plot_performance_logs()
