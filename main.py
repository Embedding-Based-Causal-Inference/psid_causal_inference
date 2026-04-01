from sklearn.linear_model import LogisticRegression
import numpy as np
from src.diagnostics import compute_propensity_diagnostics, representational_separability, perturbation_sensitivity
import json
import os

def evaluate_pipeline(name: str, y: np.ndarray, t: np.ndarray, R_test: np.ndarray, R_perturbed: np.ndarray = None):
    """
    Given computed R embeddings on the dataset (via cross-fitting), calculate diagnostics.
    """
    results = {}
    print(f"\n--- Evaluating {name} ---")
    
    # 1. Overlap / Separability (Section 9)
    # Fit simple propensity model
    lr = LogisticRegression(max_iter=1000)
    lr.fit(R_test, t)
    e_hat_test = lr.predict_proba(R_test)[:, 1]
    
    auc = representational_separability(t, e_hat_test)
    results["AUC(T <- R)"] = auc
    print(f"Propensity AUC: {auc:.3f}")
    
    diag = compute_propensity_diagnostics(t, e_hat_test)
    results.update(diag)
    print(f"Extremes Fraction (e < 0.05 or e > 0.95): {diag['extremes_fraction']:.3f}")
    print(f"Effective Sample Size: {diag['effective_sample_size']:.1f} / {len(t)}")
    
    # 2. Stability / Perturbation Sensitivity (Section 10.1)
    if R_perturbed is not None:
        stab = perturbation_sensitivity(R_test, R_perturbed)
        results.update(stab)
        print(f"Mean Perturbation Delta: {stab['mean_delta']:.4f}")
        
    return results

def run_minimal_experiment_matrix(W, X, T, Y, W_traj_C, W_tuples_D, W_tuples_F):
    from src.config import PipelineConfig
    from src.cross_fitting import cross_fit_pipeline
    
    # Import pipelines
    from src.pipelines.pipeline_a import PipelineA
    from src.pipelines.pipeline_b import PipelineB
    from src.pipelines.pipeline_c import PipelineC
    from src.pipelines.pipeline_d import PipelineD1, PipelineD2, PipelineD3
    from src.pipelines.pipeline_e import PipelineE
    from src.pipelines.pipeline_f import PipelineF
    from src.pipelines.pipeline_g import PipelineG
    
    config = PipelineConfig()
    
    # Ensure directories
    os.makedirs("configs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Save config
    config.save("configs/run_config.json")
    
    matrix = {
        # "A (TF-IDF)": (PipelineA, W, None),
        # "B (MiniLM+PCA)": (PipelineB, W, None),
        # "C (Trajectory)": (PipelineC, W_traj_C, None),
        # "D1 (Concat)": (PipelineD1, W_tuples_D, None),
        # "D2 (Linear Fusion)": (PipelineD2, W_tuples_D, None),
        # "D3 (Attention)": (PipelineD3, W_tuples_D, None),
        "E (Overlap-Aware)": (PipelineE, W, None),
        # "F (Stability-Tuned)": (PipelineF, W_tuples_F, None),
        # "G (Ensemble)": (PipelineG, W, None)
    }
    
    all_results = {}
    
    for name, (cls, input_data, perturbed_data) in matrix.items():
        try:
            print(f"Running Cross-Fitting for {name}...")
            # Compute cross-fitted representations
            R = cross_fit_pipeline(
                pipeline_class=cls,
                config=config,
                W=input_data,
                X=X,
                T=T,
                Y=Y
            )
            
            # (Optional) Evaluate with perturbed notes if we created them
            R_pert = None
            if perturbed_data is not None:
                R_pert = cross_fit_pipeline(cls, config, perturbed_data, X, T, Y)
                
            res = evaluate_pipeline(name, Y, T, R, R_pert)
            all_results[name] = res
            
            # Save the embeddings to disk
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
            np.save(f"results/embeddings_{safe_name}.npy", R)
            print(f"Saved embeddings to results/embeddings_{safe_name}.npy")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Failed {name} with error: {e}")
            
    with open("results/overlap_diagnostics_summary.json", "w") as f:
        json.dump(all_results, f, indent=4)
        print("\nSaved diagnostics to results/overlap_diagnostics_summary.json")

if __name__ == "__main__":
    import pandas as pd
    
    print("Loading real W_i and X covariates from 2011_full_x_with_W_2011_brackets.csv...")
    df = pd.read_csv("2011_full_x_with_W_2011_brackets.csv")
    
    # Do not limit to N=1000, process all rows
    N = len(df)
    
    W = df["W"].tolist()
    
    print(f"Loaded {len(W)} records. First record snippet:")
    print(W[0][:100] + "...")
    
    # Fake view tuples for D (Normally you would pull split columns from your data)
    W_tuples_D = [(str(w)[:len(str(w))//2], str(w)[len(str(w))//2:]) for w in W]
    # Fake augmented views for F (Normally you would apply synonym swaps)
    W_tuples_F = [(str(w), str(w).replace("Female", "Male")) for w in W] # naive permutation for demo
    
    # Trajectory version of W for Pipeline C
    import re
    W_traj_C = []
    history_by_family = {}
    
    # Since config is defined inside `run_minimal_experiment_matrix` currently,
    # let's import and configure it here first.
    from src.config import PipelineConfig
    config = PipelineConfig()
    
    for w in W:
        w_str = str(w)
        match = re.search(r"\[Family_ID:\s*(\d+)", w_str)
        fid = match.group(1) if match else "unknown"
        prior_notes = history_by_family.get(fid, [])
        
        # Limit the history to the last K notes defined in the config
        historical_window = prior_notes[-config.trajectory_K:] if config.trajectory_K > 0 else prior_notes
        
        W_traj_C.append(" ".join(historical_window + [w_str]))
        history_by_family.setdefault(fid, []).append(w_str)
    
    # Extract structural covariates X from the DataFrame
    # Drop "PID" and "W"
    x_cols = [c for c in df.columns if c not in ["PID", "W"]]
    X = df[x_cols].fillna(0).values # Ensure numeric array with no NaNs
    
    # Load actual treatment T (job training) and outcome Y (post-treatment income)
    df_out = pd.read_excel('outcome_not_null_add_race.xlsx')
    merged = df.merge(df_out, on='PID', how='left')
    T = (merged['ER53404_2013'] == 1.0).astype(int).values
    Y = merged['OUTCOME_2019'].fillna(0).values
    
    import os
    os.makedirs("results", exist_ok=True)
    np.save("results/T_values.npy", T)
    
    run_minimal_experiment_matrix(W, X, T, Y, W_traj_C, W_tuples_D, W_tuples_F)
