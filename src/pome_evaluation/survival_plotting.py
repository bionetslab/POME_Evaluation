"""Plotting functions for manuscript-ready figures."""
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import seaborn as sns
import pandas as pd
import numpy as np


def create_survival_figure(results_df, proportions_df, wilcoxon_results_df, modality_fractions_df, output_path=None):
    """
    Create a two-panel manuscript-ready figure with survival fractions and p-values.
    
    Panel A: Proportion of samples following suggestion
    Panel B: Survivor fractions with suggestion status, annotated with p-values
    
    Args:
        results_df: DataFrame with embedding_size, suggestion_followed, survived_frac, file
        proportions_df: DataFrame with embedding_size, proportion_followed, file
        wilcoxon_results_df: DataFrame with test results including p-values
        modality_fractions_df: DataFrame with modality fractions for 2019 and years prior
        output_path: path to save PDF (if None, only displays)
        
    Returns:
        matplotlib.figure.Figure: the figure object
    """
    if results_df.empty:
        print('No results to plot')
        return None
    
    mosaic = [
        ['a', 'c', 'd'],
        ['b', 'c', 'd'],
        ['e', 'f', 'g'],
        ['e', 'f', 'g']
    ]
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(16, 12), layout='constrained')
    mod2description_map = {
        'Systemic and radiotherapy': 'AST & ART',
        'Only radiotherapy': 'ART only',
        'No therapy': 'no AT',
        'Only systemic therapy': 'AST only',
        'All': 'all'
    }
    mod2label_map = {
        'All': 'd',
        'No therapy': 'e',
        'Systemic and radiotherapy': 'f',
        'Only radiotherapy': 'g',
    }
    hue_order = ['all', 'no AT', 'AST & ART','ART only', 'AST only']
    offset = transforms.ScaledTranslation(-36/72, 27/72, fig.dpi_scale_trans)
    labelfontsize = 20
    titlefontsize = 20
    ticklabelsize = 16
    xylabelsize = 18
    legendfontsize = 16
    legendtitlefontsize = 18
    pvalfontsize = 18

    # Panel a: AT modality fractions for 2019 vs prior years
    modality_fractions_df.modality = modality_fractions_df.modality.map(mod2description_map)
    sns.barplot(data=modality_fractions_df, x='year', y='modality_fraction', hue='modality', 
                hue_order=hue_order[1:], dodge=True, ax=axes['a'],
                palette=sns.color_palette("husl", 5)[1:], legend=False, gap=0.2)
    for patch in axes['a'].patches:
        patch.set_edgecolor(patch.get_facecolor())
        patch.set_linewidth(2.0)
    axes['a'].set_xlabel('Year of diagnosis', fontsize=xylabelsize)
    axes['a'].set_ylabel('Fraction of\npatients', fontsize=xylabelsize)
    axes['a'].set_yticks([0.0, 0.25, 0.5])
    axes['a'].set_ylim(bottom=0.0)
    axes['a'].set_title('Fractions of patients\nby AT modality and year', fontsize=titlefontsize)
    axes['a'].tick_params(labelsize=ticklabelsize)
    axes['a'].text(0.0, 1.0, 'a', transform=axes['a'].transAxes + offset, fontsize=labelfontsize, fontweight='bold')

    # Panel b: survival fractions by AT modality for 2019 vs prior years
    sns.barplot(data=modality_fractions_df, x='year', y='survival_fraction', hue='modality', 
                hue_order=hue_order[1:], dodge=True, ax=axes['b'],
                palette=sns.color_palette("husl", 5)[1:], gap=0.2)
    for patch in axes['b'].patches:
        patch.set_edgecolor(patch.get_facecolor())
        patch.set_linewidth(2.0)
    axes['b'].set_xlabel('Year of diagnosis', fontsize=xylabelsize)
    axes['b'].set_ylabel('5-year survival\nfraction', fontsize=xylabelsize)
    axes['b'].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axes['b'].set_title('5-year survival fractions\nby AT modality and year', fontsize=titlefontsize)
    # Shared legend of panels a and b, attached below panel a's x-axis label so that the
    # constrained layout reserves space for it (attached above b's title it overlapped a).
    handles, labels = axes['b'].get_legend_handles_labels()
    axes['b'].get_legend().remove()
    axes['a'].legend(handles, labels, title='AT modality', loc='upper center', bbox_to_anchor=(0.5, 0.0),
                     borderaxespad=3.6, ncol=2, fontsize=legendfontsize, title_fontsize=legendtitlefontsize)
    axes['b'].tick_params(labelsize=ticklabelsize)
    axes['b'].text(0.0, 1.0, 'b', transform=axes['b'].transAxes + offset, fontsize=labelfontsize, fontweight='bold')

    # Panel c: proportions of followed for 2019
    proportions_df.modality = proportions_df.modality.map(mod2description_map)
    sns.barplot(data=proportions_df, x='embedding_size', y='proportion_followed', hue='modality', 
                hue_order=hue_order[:-1], dodge=True, ax=axes['c'], 
                palette=sns.color_palette("husl", 5)[:-1], gap=0.2)
    axes['c'].set_xlabel('Embedding size', fontsize=xylabelsize)
    axes['c'].set_ylabel('Fraction POME-consistent', fontsize=xylabelsize)
    axes['c'].set_title('Fractions of patients with POME-\nconsistent AT modality (2019)', fontsize=titlefontsize)
    axes['c'].legend(title='AT modality', loc='lower left', fontsize=legendfontsize - 3,
                     title_fontsize=legendtitlefontsize - 3, ncol=2, handlelength=1.5, columnspacing=1.0)
    axes['c'].tick_params(labelsize=ticklabelsize)
    axes['c'].text(0.0, 1.0, 'c', transform=axes['c'].transAxes + offset, fontsize=labelfontsize, fontweight='bold')
    
    # Panel d - g: survivor fractions by suggestion status for each modality, annotated with p-values
    results_df.suggestion_followed = results_df.suggestion_followed.map({1: 'True', 0: 'False'})
    for mod in ['No therapy', 'Systemic and radiotherapy', 'Only radiotherapy', 'All']:
        label = mod2label_map[mod]
        mod_subset = results_df[results_df['modality'] == mod]
        sns.boxplot(data=mod_subset, x='embedding_size', y='survived_frac', hue='suggestion_followed', fill=False, ax=axes[label], 
                    gap=0.2)
        axes[label].set_xlabel('Embedding size', fontsize=xylabelsize)
        axes[label].set_ylabel('5-year survival fraction', fontsize=xylabelsize)
        # Default range 0.45-1.1 (ticks 0.5-1.0); extend it downwards when a panel has lower
        # values (small groups, e.g. ART only, can reach 0.0) instead of clipping them.
        data_min = mod_subset['survived_frac'].min()
        if pd.notna(data_min) and data_min < 0.5:
            ylim_bottom = np.floor(data_min * 5) / 5 - 0.05
            yticks = np.round(np.arange(ylim_bottom + 0.05, 1.0001, 0.2), 1)
        else:
            ylim_bottom = 0.45
            yticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        axes[label].set_yticks(yticks)
        mod_label = mod2description_map[mod]
        if mod_label == 'all':
            mod_label = 'all AT modalities'
        axes[label].set_title(f'5-year survival fractions\n(2019, {mod_label})', fontsize=titlefontsize)
        if ylim_bottom < 0.45:
            # the extended panel has data in every corner; its legend repeats those of the others
            axes[label].get_legend().remove()
        else:
            axes[label].legend(title='AT modality\nPOME-consistent', fontsize=legendfontsize, title_fontsize=legendtitlefontsize, loc='lower left')
        axes[label].tick_params(labelsize=ticklabelsize)
        
        # Add p-value annotations from Wilcoxon test below the boxplots
        if wilcoxon_results_df is not None and not wilcoxon_results_df.empty:
            embedding_sizes_sorted = sorted(mod_subset['embedding_size'].unique())
            
            # Adjust y-axis to make room for annotations below
            axes[label].set_ylim(ylim_bottom, 1.0 + 0.18 * (1.0 - ylim_bottom))
            
            y_pos = 1.0 + 0.09 * (1.0 - ylim_bottom)  # above the boxplots (1.05 for the default range)
            
            for idx, emb_size in enumerate(embedding_sizes_sorted):
                wilcoxon_results_df_mod = wilcoxon_results_df[wilcoxon_results_df['modality'] == mod]
                pval_row = wilcoxon_results_df_mod[wilcoxon_results_df_mod['embedding_size'].astype(str) == str(emb_size)]
                if not pval_row.empty:
                    pval = pval_row.iloc[0]['p_value']
                    if pd.notna(pval):
                        # Format p-value with appropriate precision
                        if pval < 0.001:
                            pval_text = r'$\it{P}$ < 0.001'
                        else:
                            pval_text = rf'$\it{{P}}$ = {pval:.3f}'
                        axes[label].text(idx, y_pos, pval_text, ha='center', fontsize=pvalfontsize)
        
        # Add panel labels
        axes[label].text(0.0, 1.0, label, transform=axes[label].transAxes + offset, fontsize=labelfontsize, fontweight='bold')
    
    if output_path:
        fig.savefig(output_path, format='pdf', bbox_inches='tight')
        print(f'Figure saved to {output_path}')
    
    return fig
