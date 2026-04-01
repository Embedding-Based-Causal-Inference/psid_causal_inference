import streamlit as st
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
import time
import os

from src.config import PipelineConfig

# Cache pipelines so we don't re-import every time
def get_pipeline_classes():
    from src.pipelines.pipeline_a import PipelineA
    from src.pipelines.pipeline_b import PipelineB
    from src.pipelines.pipeline_c import PipelineC
    from src.pipelines.pipeline_d import PipelineD1, PipelineD2, PipelineD3
    from src.pipelines.pipeline_e import PipelineE
    from src.pipelines.pipeline_f import PipelineF
    from src.pipelines.pipeline_g import PipelineG
    
    return {
        "A (TF-IDF)": PipelineA,
        "B (MiniLM+PCA)": PipelineB,
        "C (Trajectory)": PipelineC,
        "D1 (Concat)": PipelineD1,
        "D2 (Linear Fusion)": PipelineD2,
        "D3 (Attention)": PipelineD3,
        "E (Overlap-Aware)": PipelineE,
        "F (Stability-Tuned)": PipelineF,
        "G (Ensemble)": PipelineG
    }

st.set_page_config(page_title="Word Embeddings Pipeline Visualizer", layout="wide")

st.title("Word Embeddings Pipeline Visualizer")
st.markdown("Run your text processing pipelines on sample entries and visualize the resulting embeddings.")

# Sidebar Configuration
st.sidebar.header("Configuration")
pipeline_classes = get_pipeline_classes()
selected_pipeline = st.sidebar.selectbox("Select Pipeline", list(pipeline_classes.keys()))

reduce_dim = st.sidebar.slider("Reduction Dimension (n_components)", min_value=1, max_value=200, value=10, step=1)
embedding_model = st.sidebar.text_input("Embedding Model Name", value="all-MiniLM-L6-v2")

np.random.seed(42)

# Main App
st.subheader("Sample Input Text")
default_text = """Patient reported chest pain radiating to left arm. Family history of heart disease.
Routine checkup. Patient is healthy and reports no issues.
Patient with severe chest pain and breathlessness. ECG shows abnormalities.
Follow up for hypertension. Blood pressure is normal today.
Annual physical for 40 year old male, all systems normal."""

text_input = st.text_area("Enter one text sample per line:", value=default_text, height=150)
samples = [s.strip() for s in text_input.split('\n') if s.strip()]

col1, col2 = st.columns(2)
with col1:
    st.write(f"Total samples: {len(samples)}")

if st.button("Run Pipeline & Visualize", type="primary"):
    if not samples:
        st.error("Please enter at least one sample.")
    else:
        with st.spinner(f"Running {selected_pipeline}..."):
            start_time = time.time()
            
            # Setup Config
            config = PipelineConfig()
            config.reduce_dim = reduce_dim
            config.embedding_model_name = embedding_model
            
            # Set up dummy variables required for pipeline fitting
            N = len(samples)
            X = np.random.randn(N, 10)
            T = np.random.randint(0, 2, size=(N,))
            Y = np.random.randn(N) + T * 2.5
            
            # Form W based on pipeline requirement
            W = samples
            
            # For Pipelines D and F, W needs to be list of tuples
            if selected_pipeline.startswith("D") or selected_pipeline.startswith("F"):
                # Fake split or augmented tuples
                W = [(s[:len(s)//2], s[len(s)//2:]) for s in samples]
                
            # Instantiate Pipeline
            cls = pipeline_classes[selected_pipeline]
            pipeline = cls(config)
            
            # Fit and Transform
            try:
                pipeline.fit(W, X, T, Y)
                embeddings = pipeline.transform(W, X)
                
                exec_time = time.time() - start_time
                st.success(f"Successfully generated embeddings of shape {embeddings.shape} in {exec_time:.2f} seconds!")
                
                # Create tabs for different visualizations
                tab1, tab2, tab3, tab4 = st.tabs(["2D Projection (PCA)", "Cosine Similarity", "Embedding Heatmap", "Raw Data"])
                
                with tab1:
                    st.subheader("2D Projection using PCA")
                    if embeddings.shape[1] > 1 and len(samples) > 2: # need at least 3 samples to do PCA usually
                        n_col = embeddings.shape[1]
                        n_row = embeddings.shape[0]
                        
                        if n_col > 2 and n_row > 2:
                            pca_vis = PCA(n_components=2)
                            proj = pca_vis.fit_transform(embeddings)
                        elif n_col == 2:
                            proj = embeddings
                        else:
                            proj = None
                            
                        if proj is not None:
                            df_proj = pd.DataFrame({
                                'PCA1': proj[:, 0],
                                'PCA2': proj[:, 1],
                                'Text': [s[:60] + "..." if len(s) > 60 else s for s in samples]
                            })
                            fig = px.scatter(df_proj, x='PCA1', y='PCA2', text='Text', 
                                            title="Embeddings 2D Projection")
                            fig.update_traces(textposition='top center')
                            fig.update_layout(height=500)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning("Not enough dimensions/samples to compute 2D PCA.")
                    else:
                        st.info("Input at least 3 samples with embedding dimension > 1 for a 2D PCA projection.")
                        
                with tab2:
                    st.subheader("Cosine Similarity between Samples")
                    if len(samples) > 1:
                        sim_matrix = cosine_similarity(embeddings)
                        # Plot heatmap
                        fig_sim = px.imshow(sim_matrix, 
                                            text_auto=True,
                                            labels=dict(x="Sample Index", y="Sample Index", color="Similarity"),
                                            x=[f"Sample {i}" for i in range(len(samples))],
                                            y=[f"Sample {i}" for i in range(len(samples))],
                                            color_continuous_scale="Viridis")
                        st.plotly_chart(fig_sim, use_container_width=True)
                    else:
                        st.info("Need at least 2 samples to compute similarity.")
                        
                with tab3:
                    st.subheader("Embedding Vector Heatmap")
                    fig_heat = px.imshow(embeddings, 
                                        labels=dict(x="Embedding Dimension", y="Sample Index", color="Value"),
                                        y=[f"Sample {i}" for i in range(len(samples))],
                                        aspect="auto",
                                        color_continuous_scale="RdBu_r")
                    st.plotly_chart(fig_heat, use_container_width=True)
                    
                with tab4:
                    st.subheader("Raw Embeddings Dataframe")
                    col_names = [f"dim_{i}" for i in range(embeddings.shape[1])]
                    df_emb = pd.DataFrame(embeddings, columns=col_names)
                    df_emb.insert(0, "Sample_Text", samples)
                    st.dataframe(df_emb)
                    
            except Exception as e:
                import traceback
                st.error(f"Error running pipeline: {e}")
                st.code(traceback.format_exc(), language="python")
