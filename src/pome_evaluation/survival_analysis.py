"""Analysis functions for treatment recommendations."""
import pandas as pd
import numpy as np
import glob
from .survival_data_processing import load_data, load_clinical, add_modality_column, compute_knn_graph


TIE_BREAK_LEVELS = ('fraction', 'support', 'distance', 'unresolved')


def compute_suggestions(df, knn_graph, X=None, tie_break='support', return_levels=False):
    """
    Generate treatment suggestions based on k-NN survival outcomes.

    For each sample, finds neighbors and groups them by modality.
    Recommends the modality with highest survival fraction among neighbors.

    Tie-breaking (``tie_break``):
        'support' (default) -- among modalities with the same highest survival fraction, take
            the one with more neighbours; if still tied, the one whose neighbours have the
            smaller mean squared Euclidean distance to the sample (needs ``X``). Should that
            still tie, the alphabetically first modality is taken (level 'unresolved').
        'index' -- legacy: the first tied modality in neighbour index (= patient id) order.

    Args:
        df: DataFrame with 'adjuvant_therapy_modality' and 'survival_status' columns
        knn_graph: sparse matrix of k-NN connectivity
        X: embedding matrix (rows aligned with df), required for tie_break='support'
        tie_break: 'support' or 'index'
        return_levels: also return, per sample, which criterion decided the suggestion
            (one of TIE_BREAK_LEVELS; NaN without neighbours)

    Returns:
        list: suggested modalities for each sample (and the list of levels if return_levels)
    """
    if tie_break == 'support':
        if X is None:
            raise ValueError("tie_break='support' needs the embedding matrix X")
        return _compute_suggestions_support(df, knn_graph, np.asarray(X, dtype=float), return_levels)
    if tie_break != 'index':
        raise ValueError(f'unknown tie_break {tie_break!r}')
    if return_levels:
        raise ValueError("return_levels is only available for tie_break='support'")
    modalities = df['adjuvant_therapy_modality']
    surv = df['survival_status']
    suggestions = []
    n_samples = df.shape[0]
    
    for i in range(n_samples):
        neigh = knn_graph[i].nonzero()[1]
        if len(neigh) == 0:
            suggestions.append(np.nan)
            continue
        
        neigh_mods = modalities.iloc[neigh]
        neigh_surv = surv.iloc[neigh]
        
        # compute survivor fraction per modality
        best_mod = np.nan
        best_frac = -1.0
        
        for mod in neigh_mods.dropna().unique():
            # Use .loc with boolean mask to get indices
            mask = (neigh_mods == mod) & (~neigh_mods.isna())
            idx = mask[mask].index
            if len(idx) > 0:
                frac = (neigh_surv.loc[idx].str.strip().str.lower() == 'living').mean()
                if frac > best_frac:
                    best_frac = frac
                    best_mod = mod
        
        suggestions.append(best_mod)

    return suggestions


def _compute_suggestions_support(df, knn_graph, X, return_levels):
    """Highest survival fraction; ties -> more neighbours -> smaller mean distance."""
    mods = df['adjuvant_therapy_modality'].to_numpy(dtype=object)
    alive = df['survival_status'].astype(str).str.strip().str.lower().eq('living').to_numpy()
    suggestions, levels = [], []
    for i in range(df.shape[0]):
        nb = knn_graph[i].nonzero()[1]
        nb = nb[pd.notna(mods[nb])]
        if len(nb) == 0:
            suggestions.append(np.nan)
            levels.append(np.nan)
            continue
        dist = ((X[nb] - X[i]) ** 2).sum(axis=1)
        cands = []
        for m in sorted(set(mods[nb])):
            sel = mods[nb] == m
            cands.append((alive[nb][sel].mean(), int(sel.sum()), dist[sel].mean(), m))
        # successively narrow the candidates: fraction (max), support (max), distance (min)
        level = 'fraction'
        for key, best, name in ((0, max, None), (1, max, 'support'), (2, min, 'distance')):
            target = best(c[key] for c in cands)
            if name is not None and len(cands) > 1:
                level = name
            cands = [c for c in cands if c[key] == target]
            if len(cands) == 1:
                break
        if len(cands) > 1:
            level = 'unresolved'
        suggestions.append(cands[0][3])
        levels.append(level)
    return (suggestions, levels) if return_levels else suggestions


def add_suggestion_column(df):
    """Add pome_consistent binary column (1 if the POME suggestion equals the received modality)."""
    if 'suggested_adjuvant_treatment_modality' in df.columns and 'adjuvant_therapy_modality' in df.columns:
        df['pome_consistent'] = (
            df['suggested_adjuvant_treatment_modality'] == df['adjuvant_therapy_modality']
        ).astype(int)
    return df


def compute_adjuvant_therapy_modality_fractions(year_filter=2019):
    """
    Compute fractions of patients in each adjuvant therapy modality for a given year.

    Uses the full HANCOCK cohort (``survival_data_processing.load_clinical()``); the result
    does not depend on any embedding.

    Args:
        year_filter: year to filter on (e.g., 2019)
    Returns:
        DataFrame with modality fractions and survival fractions per modality for the specified year and prior years
    """
    df = add_modality_column(load_clinical())

    modality_fractions = []
    for mod in df['adjuvant_therapy_modality'].unique():
        mod_subset = df[df['year_of_initial_diagnosis'] < year_filter]
        n_patients_before_year_filter = len(mod_subset)
        if n_patients_before_year_filter > 0:
            mod_subset = mod_subset[mod_subset['adjuvant_therapy_modality'] == mod]
            modality_fraction = len(mod_subset) / n_patients_before_year_filter
            survival_fraction = (mod_subset['survival_status'].astype(str).str.strip().str.lower() == 'living').mean()
            modality_fractions.append({'modality': mod, 
                                       'modality_fraction': modality_fraction, 
                                       'survival_fraction': survival_fraction, 
                                       'year': f"< {year_filter}"})
        
        mod_subset = df[df['year_of_initial_diagnosis'] == year_filter]
        n_year_filter = len(mod_subset)
        if n_year_filter > 0:
            mod_subset = mod_subset[mod_subset['adjuvant_therapy_modality'] == mod]
            modality_fraction = len(mod_subset) / n_year_filter
            survival_fraction = (mod_subset['survival_status'].astype(str).str.strip().str.lower() == 'living').mean()
            modality_fractions.append({'modality': mod, 
                                       'modality_fraction': modality_fraction, 
                                       'survival_fraction': survival_fraction, 
                                       'year': f"{year_filter}"})

    modality_fractions_df = pd.DataFrame(modality_fractions)
    
    return modality_fractions_df


def process_multi_file_analysis(glob_pattern, feature_cols=None, year_filter=2019, n_neighbors=10,
                                tie_break='support', decisions=None):
    """
    Process multiple data files and compute survival fractions by embedding size and pome_consistent.

    Args:
        glob_pattern: glob pattern to match data files (e.g., 'data/HANCOCK_samples_*.tsv')
        feature_cols: list of feature column names; None (default) = all ``dim_*`` columns of
            each file, so every embedding size uses all of its dimensions
        year_filter: year to filter on (if None, use all data)
        n_neighbors: number of neighbors for k-NN
        tie_break: 'support' (default) or 'index' (legacy), see ``compute_suggestions``
        decisions: optional list; if given, one dict per evaluated patient and file is appended
            (file, embedding_size, patient, actual and suggested modality, survival_status and,
            for tie_break='support', the deciding criterion ``tie_level``)

    Returns:
        tuple: (results_df, proportions_df)
    """
    results = []
    proportions = []
    files = sorted(glob.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(f'no files match {glob_pattern}')

    for fpath in files:
        # parse embedding size from filename
        name = fpath.split('/')[-1]
        parts = name.replace('.tsv', '').split('_')
        emb = int(parts[2]) if len(parts) >= 3 else None
        
        # load file
        df_i = load_data(fpath)
        
        # compute modality column
        df_i = add_modality_column(df_i)
        
        # k-NN graph on feature dims
        cols_i = feature_cols if feature_cols is not None else [c for c in df_i.columns if c.startswith('dim_')]
        if cols_i and all(col in df_i.columns for col in cols_i):
            X_i = df_i[cols_i].values
            years_i = df_i['year_of_initial_diagnosis'].values if 'year_of_initial_diagnosis' in df_i.columns else None
            knn_i = compute_knn_graph(X_i, years_i, n_neighbors=n_neighbors)
            
            # compute suggestions
            if tie_break == 'support':
                sugg, levels = compute_suggestions(df_i, knn_i, X=X_i, tie_break='support',
                                                   return_levels=True)
                df_i['tie_level'] = levels
            else:
                sugg = compute_suggestions(df_i, knn_i, tie_break=tie_break)
            df_i['suggested_adjuvant_treatment_modality'] = sugg
            df_i = add_suggestion_column(df_i)
        
        # filter by year if specified
        if year_filter is not None and 'year_of_initial_diagnosis' in df_i.columns:
            subset = df_i[df_i['year_of_initial_diagnosis'] == year_filter]
            n_hist = int((df_i['year_of_initial_diagnosis'] < year_filter).sum())
            print(f"{name}: {len(cols_i)} dims, {len(subset)} patients diagnosed in {year_filter}, "
                  f"{n_hist} earlier")
        else:
            subset = df_i

        if decisions is not None and 'suggested_adjuvant_treatment_modality' in subset.columns:
            for pid, r in subset.iterrows():
                decisions.append({'file': name, 'embedding_size': emb, 'patient': r.iloc[0],
                                  'actual': r['adjuvant_therapy_modality'],
                                  'suggested': r['suggested_adjuvant_treatment_modality'],
                                  'survival_status': r['survival_status'],
                                  'tie_level': r.get('tie_level', np.nan)})

        # compute survival fractions by pome_consistent overall and by modality
        if 'survival_status' in subset.columns and 'pome_consistent' in subset.columns:
            total_count = subset.shape[0]
            
            for consistent_val in [0, 1]:
                sub2 = subset[subset['pome_consistent'] == consistent_val]
                if sub2.shape[0] > 0:
                    frac = (sub2['survival_status'].astype(str).str.strip().str.lower() == 'living').mean()
                else:
                    frac = np.nan
                
                results.append({
                    'embedding_size': emb,
                    'pome_consistent': consistent_val,
                    'survived_frac': frac,
                    'file': name,
                    'modality': 'All'
                })

                for mod in subset['adjuvant_therapy_modality'].dropna().unique():
                    mod_sub = sub2[sub2['adjuvant_therapy_modality'] == mod]
                    if mod_sub.shape[0] > 0:
                        frac_mod = (mod_sub['survival_status'].astype(str).str.strip().str.lower() == 'living').mean()
                    else:
                        frac_mod = np.nan
                    
                    results.append({
                        'embedding_size': emb,
                        'pome_consistent': consistent_val,
                        'survived_frac': frac_mod,
                        'file': name,
                        'modality': mod
                    })

            # compute proportions of POME-consistent patients overall and by modality
            sub_consistent = subset[subset['pome_consistent'] == 1]
            prop = sub_consistent.shape[0] / total_count if total_count > 0 else np.nan
            proportions.append({'embedding_size': emb, 
                                'proportion_pome_consistent': prop, 
                                'file': name,
                                'modality': 'All'
            })

            for mod in subset['adjuvant_therapy_modality'].dropna().unique():
                mod_count = (subset['adjuvant_therapy_modality'] == mod).sum()
                if mod_count > 0:
                    prop = sub_consistent[sub_consistent['adjuvant_therapy_modality'] == mod].shape[0] / mod_count
                    proportions.append({
                        'embedding_size': emb,
                        'proportion_pome_consistent': prop,
                        'file': name,
                        'modality': mod
                    })
    
    results_df = pd.DataFrame(results)
    proportions_df = pd.DataFrame(proportions)
    
    return results_df, proportions_df
