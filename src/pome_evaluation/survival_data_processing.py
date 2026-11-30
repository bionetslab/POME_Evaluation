"""Data loading and preprocessing utilities."""
import os

import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.sparse import lil_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUT_DATASETS = os.path.join(PROJECT_ROOT, 'data', 'input_datasets')
# POME input (rows = variables, columns = samples '1'..'763' + 'type'); no outcome/therapy variables
HANCOCK_GRAPH = os.path.join(INPUT_DATASETS, 'hancock_wo_targets_graph.tsv')
# features + outcome + therapy columns, rows 'Patient_<k>' (k = graph sample id), -99 = missing
HANCOCK_CLINICAL_SOURCE = os.path.join(INPUT_DATASETS, 'hancock_with_targets_and_therapy.tsv')

# The 29 outcome / follow-up / therapy columns of the use case (same set and order as in
# the original data/HANCOCK_survival_embeddings/*.tsv files).
CLINICAL_COLUMNS = [
    'days_to_rfs_event', 'rfs_event', 'adjuvant_systemic_therapy', 'first_treatment_modality',
    'days_to_metastasis_1', 'adjuvant_treatment_intent', 'adjuvant_radiotherapy_modality',
    'survival_status', 'days_to_progress_1', 'metastasis_2_locations', 'progress_1',
    'metastasis_1_locations', 'metastasis_3_locations', 'first_treatment_intent',
    'adjuvant_radiochemotherapy', 'days_to_progress_2', 'survival_status_with_cause',
    'adjuvant_systemic_therapy_modality', 'progress_2', 'metastasis_4_locations',
    'days_to_metastasis_2', 'days_to_last_information', 'year_of_initial_diagnosis',
    'days_to_recurrence', 'days_to_metastasis_4', 'recurrence', 'days_to_first_treatment',
    'days_to_metastasis_3', 'adjuvant_radiotherapy',
]
# Integer codes of the source table -> the string labels used by the analysis.
_DECODE = {
    'survival_status': {0.0: 'deceased', 1.0: 'living'},
    'survival_status_with_cause': {0.0: 'deceased', 1.0: 'deceased not tumor specific',
                                   2.0: 'deceased tumor specific', 3.0: 'living'},
    'recurrence': {0.0: 'no', 1.0: 'yes'},
}


def load_data(filepath, sep='\t'):
    """Load TSV data file."""
    return pd.read_csv(filepath, sep=sep)


def load_clinical(path=HANCOCK_CLINICAL_SOURCE):
    """Outcome/therapy table of the HANCOCK use case, indexed by the POME graph sample id (int).

    Reads ``hancock_with_targets_and_therapy.tsv`` (rows ``Patient_<k>``, NOT sorted by k),
    maps ``Patient_<k>`` -> ``k`` (= the sample column name in ``hancock_wo_targets_graph.tsv``),
    turns the -99 missing code into NaN and decodes the integer-coded outcome columns. The
    result equals the clinical columns of the original ``data/HANCOCK_survival_embeddings``
    files (checked on all 29 columns x 763 patients).
    """
    df = pd.read_csv(path, sep='\t', index_col=0)
    df.index = df.index.str.replace('Patient_', '', regex=False).astype(int)
    df = df[CLINICAL_COLUMNS].sort_index()
    df = df.mask(df.isin([-99, -99.0, '-99', '-99.0']))
    for col, mapping in _DECODE.items():
        df[col] = pd.to_numeric(df[col]).map(mapping)
    df['year_of_initial_diagnosis'] = df['year_of_initial_diagnosis'].astype(int)
    return df


def compute_modality(row):
    """
    Convert adjuvant therapy columns to modality category.
    
    Args:
        row: pandas Series with 'adjuvant_systemic_therapy' and 'adjuvant_radiotherapy'
        
    Returns:
        str: One of 'No therapy', 'Only systemic therapy', 'Only radiotherapy', 'Systemic and radiotherapy', or NaN
    """
    sys = row.get('adjuvant_systemic_therapy')
    rad = row.get('adjuvant_radiotherapy')
    
    def is_yes(val):
        return isinstance(val, str) and val.strip().lower() == 'yes'
    
    if pd.isna(sys) and pd.isna(rad):
        return np.nan
    
    sys_yes = is_yes(sys)
    rad_yes = is_yes(rad)
    
    if not sys_yes and not rad_yes:
        return 'No therapy'
    if sys_yes and not rad_yes:
        return 'Only systemic therapy'
    if not sys_yes and rad_yes:
        return 'Only radiotherapy'
    if sys_yes and rad_yes:
        return 'Systemic and radiotherapy'
    
    return np.nan


def add_modality_column(df):
    """Add adjuvant_therapy_modality column to dataframe."""
    if 'adjuvant_systemic_therapy' in df.columns and 'adjuvant_radiotherapy' in df.columns:
        df['adjuvant_therapy_modality'] = df.apply(compute_modality, axis=1)
    return df


def compute_knn_graph(X, years, n_neighbors=10):
    """
    Compute k-NN connectivity graph with temporal constraints.
    
    Only samples with earlier year_of_initial_diagnosis can be neighbors.
    
    Args:
        X: feature matrix (n_samples, n_features)
        years: array of year_of_initial_diagnosis
        n_neighbors: number of neighbors
        
    Returns:
        scipy.sparse.csr_matrix: sparse adjacency matrix
    """
    if years is None:
        from sklearn.neighbors import kneighbors_graph
        return kneighbors_graph(X, n_neighbors=n_neighbors, mode='connectivity', metric='sqeuclidean', include_self=False)
    
    dist = pairwise_distances(X, metric='sqeuclidean')
    n_samples = X.shape[0]
    
    # mask: do not consider j if year[j] >= year[i]
    mask = np.ones_like(dist, dtype=bool)
    for i in range(n_samples):
        mask[i, :] = years < years[i]
    
    # set distances to inf where mask is False (cannot be neighbor)
    filtered = np.where(mask, dist, np.inf)
    
    # for each row, find indices of k smallest distances
    neighbors = np.argsort(filtered, axis=1)[:, :n_neighbors]
    
    # build adjacency matrix
    knn_graph = lil_matrix((n_samples, n_samples), dtype=int)
    for i in range(n_samples):
        for j in neighbors[i]:
            if not np.isinf(filtered[i, j]):
                knn_graph[i, j] = 1
    
    return knn_graph.tocsr()
