import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from sklearn.decomposition import PCA

def main():
    results_dir = "results"
    t_path = os.path.join(results_dir, "T_values.npy")
    
    if not os.path.exists(t_path):
        print(f"Error: Could not find {t_path}.")
        return
        
    T = np.load(t_path)
    idx_control = (T == 0)
    idx_treated = (T == 1)
    
    # Find all embeddings
    embedding_files = sorted(glob.glob(os.path.join(results_dir, "embeddings_*.npy")))
    if not embedding_files:
        print("No embedding files found!")
        return
        
    # We want a grid. Let's find how many pipelines.
    num_plots = len(embedding_files)
    cols = 3
    rows = (num_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()
    
    for i, file_path in enumerate(embedding_files):
        ax = axes[i]
        basename = os.path.basename(file_path)
        name_parts = basename.replace("embeddings_", "").replace(".npy", "").split("_", 1)
        
        # Determine a pretty title: e.g. "Pipeline C (Trajectory)"
        pipeline_code = name_parts[0]
        desc = name_parts[1].replace("_", " ") if len(name_parts) > 1 else ""
        title = f"Pipeline {pipeline_code}\n({desc})"
        
        R = np.load(file_path)
        
        try:
            # PCA
            pca = PCA(n_components=2)
            R_pca = pca.fit_transform(R)
            
            # t-SNE
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, random_state=42)
            R_tsne = tsne.fit_transform(R)
            
            # Plot PCA
            ax.scatter(R_pca[idx_control, 0], R_pca[idx_control, 1], 
                       alpha=0.5, label='Control', color='#1f77b4', s=10)
            ax.scatter(R_pca[idx_treated, 0], R_pca[idx_treated, 1], 
                       alpha=0.5, label='Treated', color='#ff7f0e', s=10)
            ax.set_title(title + "\nPCA", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            
            # We need to find the next axis for TSNE.
            # actually we must reconfigure grid. Instead of overriding, let's just plot PCA for now.
            # Or wait, I will plot TSNE instead! Because it usually looks better. Let's do TSNE!
            ax.clear()
            ax.scatter(R_tsne[idx_control, 0], R_tsne[idx_control, 1], 
                       alpha=0.5, label='Control', color='#1f77b4', s=10)
            ax.scatter(R_tsne[idx_treated, 0], R_tsne[idx_treated, 1], 
                       alpha=0.5, label='Treated', color='#ff7f0e', s=10)
            ax.set_title(title + "\nt-SNE", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            
            if i == 0:
                ax.legend(loc='best', fontsize=9)
                
        except Exception as e:
            ax.set_title(f"Failed to plot {pipeline_code}")
            ax.text(0.5, 0.5, str(e), ha='center', va='center')
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    output_path = os.path.join(results_dir, "all_pipelines_grid.png")
    plt.savefig(output_path, dpi=300)
    print(f"Grid visualization saved to {output_path}")

if __name__ == "__main__":
    main()
