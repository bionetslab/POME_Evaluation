"""Statistical testing functions."""
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from itertools import product 


def perform_wilcoxon_tests(results_df):
    """
    Perform paired Wilcoxon signed-rank tests on survival fractions.
    
    Tests whether survival fractions are higher for pome_consistent=1 vs =0.
    Pairing is done by file.
    
    Args:
        results_df: DataFrame with columns: embedding_size, pome_consistent, survived_frac, file
        
    Returns:
        pd.DataFrame: Test results with columns for each embedding size and overall
    """
    if results_df.empty:
        return pd.DataFrame()
    
    embedding_sizes = sorted(results_df['embedding_size'].unique())
    modalities = sorted(results_df['modality'].unique())
    test_results = []
    
    # Test separately for each embedding size
    for emb_size, mod in product(embedding_sizes, modalities):
        subset = results_df[(results_df['embedding_size'] == emb_size) & (results_df['modality'] == mod)]
        
        # Pivot to pair by file
        pivoted = subset.pivot_table(index='file', columns='pome_consistent', values='survived_frac')
        consistent = pivoted[1].dropna()
        inconsistent = pivoted[0].dropna()
        
        # Keep only paired observations
        paired_mask = (~consistent.isna()) & (~inconsistent.isna())
        consistent_paired = consistent[paired_mask]
        inconsistent_paired = inconsistent[paired_mask]
        
        n_pairs = len(consistent_paired)
        
        if n_pairs > 0:
            stat, pval = wilcoxon(consistent_paired, inconsistent_paired, alternative='greater')
            test_results.append({
                'embedding_size': emb_size,
                'modality': mod,
                'n_pairs': n_pairs,
                'mean_consistent': consistent_paired.mean(),
                'std_consistent': consistent_paired.std(),
                'mean_inconsistent': inconsistent_paired.mean(),
                'std_inconsistent': inconsistent_paired.std(),
                'test_statistic': stat,
                'p_value': pval
            })
        else:
            test_results.append({
                'embedding_size': emb_size,
                'modality': mod,
                'n_pairs': 0,
                'mean_consistent': np.nan,
                'std_consistent': np.nan,
                'mean_inconsistent': np.nan,
                'std_inconsistent': np.nan,
                'test_statistic': np.nan,
                'p_value': np.nan
            })
    
    # Test across all embedding sizes (still paired by file)
    for mod in modalities:
        subset = results_df[results_df['modality'] == mod]
        pivoted_all = subset.pivot_table(index='file', columns='pome_consistent', values='survived_frac')
        consistent_all = pivoted_all[1].dropna()
        inconsistent_all = pivoted_all[0].dropna()
        
        paired_mask_all = (~consistent_all.isna()) & (~inconsistent_all.isna())
        consistent_all_paired = consistent_all[paired_mask_all]
        inconsistent_all_paired = inconsistent_all[paired_mask_all]
        
        n_pairs_all = len(consistent_all_paired)
        
        if n_pairs_all > 0:
            stat, pval = wilcoxon(consistent_all_paired, inconsistent_all_paired, alternative='greater')
            test_results.append({
                'embedding_size': 'all',
                'modality': mod,
                'n_pairs': n_pairs_all,
                'mean_consistent': consistent_all_paired.mean(),
                'std_consistent': consistent_all_paired.std(),
                'mean_inconsistent': inconsistent_all_paired.mean(),
                'std_inconsistent': inconsistent_all_paired.std(),
                'test_statistic': stat,
                'p_value': pval
            })
        else:
            test_results.append({
                'embedding_size': 'all',
                'modality': mod,
                'n_pairs': 0,
                'mean_consistent': np.nan,
                'std_consistent': np.nan,
                'mean_inconsistent': np.nan,
                'std_inconsistent': np.nan,
                'test_statistic': np.nan,
                'p_value': np.nan
            })
    
    return pd.DataFrame(test_results)
