import json
import matplotlib.pyplot as plt
import os
import numpy as np

def main():
    results_dir = "results"
    summary_path = os.path.join(results_dir, "overlap_diagnostics_summary.json")
    
    if not os.path.exists(summary_path):
        print(f"Error: Could not find {summary_path}. Ensure main.py was run.")
        return
        
    with open(summary_path, 'r') as f:
        data = json.load(f)
        
    # We will plot the propensity score distribution metrics from diagnostics
    # since we didn't save the actual e_hat arrays.
    # We only have metrics like AUC, effective_sample_size, extremes_fraction
    
    pipelines = list(data.keys())
    aucs = [data[p].get("AUC(T <- R)", 0) for p in pipelines]
    extremes = [data[p].get("extremes_fraction", 0) for p in pipelines]
    
    x = np.arange(len(pipelines))
    width = 0.35
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    ax1.set_xlabel('Pipelines')
    ax1.set_ylabel('AUC (T <- R)', color='tab:blue')
    bars1 = ax1.bar(x - width/2, aucs, width, label='Propensity AUC', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_xticks(x)
    ax1.set_xticklabels(pipelines, rotation=45, ha='right')
    
    # Ideally AUC is near 0.5 (perfect overlap), >0.8 is bad separation.
    ax1.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Ideal AUC (0.5)')
    
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Extremes Fraction', color='tab:red')  
    bars2 = ax2.bar(x + width/2, extremes, width, label='Extremes Frac', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    
    plt.title('Propensity Score Diagnostics Across Pipelines')
    fig.tight_layout()
    
    output_path = os.path.join(results_dir, "propensity_diagnostics.png")
    plt.savefig(output_path, dpi=300)
    print(f"Propensity diagnostics visualization saved to {output_path}")

if __name__ == "__main__":
    main()
