import os
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def visualize_embeddings():
    """Reads saved embeddings in results/ and generates interactive Plotly visualizations."""
    
    results_dir = "results"
    output_dir = "results/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Try to load texts to use as hover labels
    try:
        df = pd.read_csv("wi_deterministic.csv")
        # main.py used head(1000)
        texts = df["Wi_Deterministic"].head(1000).tolist()
    except Exception as e:
        print(f"Could not load texts for hover labels: {e}")
        texts = [f"Sample {i}" for i in range(1000)]
        
    # Get all .npy files in results/
    embedding_files = [f for f in os.listdir(results_dir) if f.startswith("embeddings_") and f.endswith(".npy")]
    
    if not embedding_files:
        print(f"No embedding files found in {results_dir}/")
        return
        
    for file in embedding_files:
        pipeline_name = file.replace("embeddings_", "").replace(".npy", "")
        print(f"\nVisualizing embeddings for {pipeline_name}...")
        
        # Load embeddings
        emb = np.load(os.path.join(results_dir, file))
        
        # We need 2D for plotting
        if emb.shape[1] > 2:
            print("  Applying PCA (2 components)...")
            pca = PCA(n_components=2)
            emb_2d_pca = pca.fit_transform(emb)
            
            print("  Applying t-SNE (2 components)...")
            # t-SNE logic: perplexity must be less than sample size
            perplexity = min(30, emb.shape[0] - 1)
            tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
            emb_2d_tsne = tsne.fit_transform(emb)
        else:
            emb_2d_pca = emb
            emb_2d_tsne = emb
            
        # Create DataFrames
        hover_texts = [t[:100] + "..." if len(t) > 100 else t for t in texts]
        
        # We might have less texts than embeddings if main.py behavior changed, check length
        n_samples = emb.shape[0]
        if len(hover_texts) != n_samples:
           hover_texts = [f"Sample {i}" for i in range(n_samples)]
            
        df_pca = pd.DataFrame({'x': emb_2d_pca[:, 0], 'y': emb_2d_pca[:, 1], 'text': hover_texts})
        df_tsne = pd.DataFrame({'x': emb_2d_tsne[:, 0], 'y': emb_2d_tsne[:, 1], 'text': hover_texts})
        
        # Plot PCA
        fig_pca = px.scatter(df_pca, x='x', y='y', hover_data=['text'], title=f"PCA of {pipeline_name} Embeddings")
        pca_out = os.path.join(output_dir, f"{pipeline_name}_pca.html")
        fig_pca.write_html(pca_out)
        print(f"  Saved PCA plot to {pca_out}")
        
        # Plot t-SNE
        fig_tsne = px.scatter(df_tsne, x='x', y='y', hover_data=['text'], title=f"t-SNE of {pipeline_name} Embeddings")
        tsne_out = os.path.join(output_dir, f"{pipeline_name}_tsne.html")
        fig_tsne.write_html(tsne_out)
        print(f"  Saved t-SNE plot to {tsne_out}")

if __name__ == "__main__":
    visualize_embeddings()
