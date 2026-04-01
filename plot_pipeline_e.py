import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def main():
    emb_path = "results/embeddings_E_Overlap-Aware.npy"
    t_path = "results/T_values.npy"
    
    if not os.path.exists(emb_path):
        print(f"Error: Could not find {emb_path}. Ensure main.py was run.")
        return
        
    if not os.path.exists(t_path):
        print(f"Error: Could not find {t_path}.")
        return
        
    R = np.load(emb_path)
    T = np.load(t_path)
    
    print(f"Loaded embeddings array of shape {R.shape}")
    print(f"Loaded T array of shape {T.shape}")
    
    # We will use PCA to reduce to 2 dimensions for visualization
    # If the dimension is large, PCA is fast and interpretable.
    print("Running PCA to 2 dimensions...")
    pca = PCA(n_components=2)
    R_pca = pca.fit_transform(R)
    
    print("Running t-SNE to 2 dimensions...")
    tsne = TSNE(n_components=2, random_state=42)
    R_tsne = tsne.fit_transform(R)
    
    # Separate treated and control groups
    idx_control = (T == 0)
    idx_treated = (T == 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot PCA
    axes[0].scatter(R_pca[idx_control, 0], R_pca[idx_control, 1], 
                alpha=0.6, label='Control (T=0)', color='#1f77b4', edgecolors='w', s=50)
    axes[0].scatter(R_pca[idx_treated, 0], R_pca[idx_treated, 1], 
                alpha=0.6, label='Treated (T=1)', color='#ff7f0e', edgecolors='w', s=50)
    axes[0].set_title("Pipeline E (Overlap-Aware) - PCA")
    axes[0].set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot t-SNE
    axes[1].scatter(R_tsne[idx_control, 0], R_tsne[idx_control, 1], 
                alpha=0.6, label='Control (T=0)', color='#1f77b4', edgecolors='w', s=50)
    axes[1].scatter(R_tsne[idx_treated, 0], R_tsne[idx_treated, 1], 
                alpha=0.6, label='Treated (T=1)', color='#ff7f0e', edgecolors='w', s=50)
    axes[1].set_title("Pipeline E (Overlap-Aware) - t-SNE")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = "results/pipeline_e_plot.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    main()
