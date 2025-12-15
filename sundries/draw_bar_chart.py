import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.cm as cm

# 1. Data Transcription (same as before)
data = {
    'model_name': [
        'ChatQA-Context', 'ChatQA-Context', 'ChatQA-Context', 'ChatQA-Context', 'ChatQA-Context', 'ChatQA-Context',
        'ChatQA-Context_lastturn', 'ChatQA-Context_lastturn', 'ChatQA-Context_lastturn', 'ChatQA-Context_lastturn', 'ChatQA-Context_lastturn',
        'chatqa-modernbert-base', 'chatqa-modernbert-base', 'chatqa-modernbert-base', 'chatqa-modernbert-base', 'chatqa-modernbert-base', 'chatqa-modernbert-base',
        'chatqa-modernbert-base_lastturn', 'chatqa-modernbert-base_lastturn', 'chatqa-modernbert-base_lastturn', 'chatqa-modernbert-base_lastturn', 'chatqa-modernbert-base_lastturn',
        'DocChat-Context', 'DocChat-Context', 'DocChat-Context', 'DocChat-Context', 'DocChat-Context', 'DocChat-Context',
        'DocChat-Context_lastturn', 'DocChat-Context_lastturn', 'DocChat-Context_lastturn', 'DocChat-Context_lastturn', 'DocChat-Context_lastturn',
        'mtr-modernbert-base', 'mtr-modernbert-base', 'mtr-modernbert-base', 'mtr-modernbert-base', 'mtr-modernbert-base', 'mtr-modernbert-base',
        'mtr-modernbert-base_lastturn', 'mtr-modernbert-base_lastturn', 'mtr-modernbert-base_lastturn', 'mtr-modernbert-base_lastturn', 'mtr-modernbert-base_lastturn'
    ],
    'dataset_name': [
        'wo/ Rewrite', 'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'wo/ Rewrite', 'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'wo/ Rewrite', 'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'wo/ Rewrite', 'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B',
        'w/ Qwen2.5-3B', 'w/ Qwen2.5-7B', 'w/ Qwen2.5-14B', 'w/ Qwen2.5-32B', 'w/ Qwen2.5-72B'
    ],
    'recall@20': [51, 51, 51, 50, 50, 50, 85, 86, 86, 86, 87, 53, 52, 52, 52, 52, 52, 71, 72, 73, 73, 74, 41, 61, 59, 59, 59, 57, 86, 87, 87, 87, 88, 85, 84, 83, 83, 83, 84, 78, 79, 80, 80, 81]
}
df = pd.DataFrame(data)

df['base_model_root'] = df['model_name'].str.replace('_lastturn', '')
df['is_lastturn'] = df['model_name'].str.contains('_lastturn')

datasets = sorted(df['dataset_name'].unique())
base_model_roots = sorted(df['base_model_root'].unique())

n_datasets = len(datasets)
n_base_roots = len(base_model_roots)

# Setup plot with increased DPI for better clarity
fig, ax = plt.subplots(figsize=(15, 15), subplot_kw={'projection': 'polar'}, dpi=300)

# Angular width for each dataset sector
angle_per_dataset_sector = (2 * np.pi) / n_datasets

# Angular width available for the group of model bars within one dataset sector
bar_group_angular_width_in_sector = angle_per_dataset_sector * 0.85

# Angular width allocated for each individual model_root's bar(s)
theta_slot_per_model_root = bar_group_angular_width_in_sector / n_base_roots

# Actual width of the bars (make them slightly narrower than their slot to create visual separation)
individual_bar_width = theta_slot_per_model_root * 0.9

# Colors for base_model_roots
model_root_colors = cm.tab10.colors[:n_base_roots]  # Adjusting to handle deprecation

# For unified legend
legend_handles = []
legend_handles.append(Patch(facecolor='gray', alpha=0.6, edgecolor='black', label='Base Model'))
legend_handles.append(Patch(facecolor='gray', alpha=0.9, edgecolor='black', hatch='//', label='_lastturn Model'))
legend_handles.append(Patch(facecolor='none', edgecolor='none', label='--- Model Types ---'))

for root_name, color in zip(base_model_roots, model_root_colors):
    legend_handles.append(Patch(facecolor=color, edgecolor=color, label=root_name))

# Color map for dataset background colors
dataset_colors = cm.tab20.colors[:n_datasets]  # Adjusting to handle deprecation

# Plotting
for i, dataset_name_val in enumerate(datasets):
    # Calculate center angle for the current dataset's sector
    sector_start_angle = i * angle_per_dataset_sector
    sector_mid_angle = sector_start_angle + (angle_per_dataset_sector / 2)

    # Adding background color for dataset separation with different colors
    dataset_color = dataset_colors[i]

    # Use ax.pie() to fill the background color for each dataset sector
    wedges, _ = ax.pie([1], [sector_start_angle, sector_start_angle + angle_per_dataset_sector],
                        radius=1.2, wedgeprops={'facecolor': dataset_color, 'alpha': 0.3},)

    # Calculate the angular positions for each base_model_root within this sector
    model_root_offsets_from_sector_center = np.linspace(
        -bar_group_angular_width_in_sector / 2 + theta_slot_per_model_root / 2,
        bar_group_angular_width_in_sector / 2 - theta_slot_per_model_root / 2,
        n_base_roots
    )
    
    for j, base_model_root_val in enumerate(base_model_roots):
        # Specific theta for this model_root's bar(s) in the current sector
        current_theta_model_specific = sector_mid_angle + model_root_offsets_from_sector_center[j]
        
        model_color = model_root_colors[j]
        
        base_model_data = df[
            (df['dataset_name'] == dataset_name_val) &
            (df['model_name'] == base_model_root_val)
        ]
        
        lastturn_model_data = df[
            (df['dataset_name'] == dataset_name_val) &
            (df['model_name'] == base_model_root_val + '_lastturn')
        ]
        
        if not base_model_data.empty:
            recall_base = base_model_data['recall@20'].iloc[0]
            ax.bar(current_theta_model_specific, recall_base, 
                   width=individual_bar_width, bottom=0.0, 
                   color=model_color, alpha=0.6, edgecolor='black', linewidth=0.5, zorder=2)

        if not lastturn_model_data.empty:
            recall_lastturn = lastturn_model_data['recall@20'].iloc[0]
            ax.bar(current_theta_model_specific, recall_lastturn, 
                   width=individual_bar_width, bottom=0.0, 
                   color=model_color, alpha=0.9, hatch='//', edgecolor='black', linewidth=0.5, zorder=3)

# Configure polar plot
ax.set_xticks([]) # Remove default angular ticks, we'll label sectors manually
max_recall = df['recall@20'].max()
ax.set_ylim(0, max_recall * 1.2) # Extend radial limit for labels
ax.set_rlabel_position(0) # Position radial labels at angle 0
ax.tick_params(axis='y', labelsize=12)
ax.grid(True, linestyle='--', alpha=0.7, zorder=0) # Softer grid lines, behind bars

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

# Add dataset sector labels
for i, dataset_name_val in enumerate(datasets):
    sector_mid_angle = (i * angle_per_dataset_sector) + (angle_per_dataset_sector / 2)
    label_radius = ax.get_rmax() * 0.95 # Place labels just inside the plot edge
    
    rotation_degrees = np.rad2deg(sector_mid_angle)
    if sector_mid_angle > np.pi / 2 and sector_mid_angle < 3 * np.pi / 2:
        rotation_degrees += 180
    
    ax.text(sector_mid_angle, label_radius, dataset_name_val,
            rotation=rotation_degrees,
            ha='center', va='center', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7), zorder=4)

# Legend
ax.legend(handles=legend_handles, title="Legend", loc="upper left", bbox_to_anchor=(1.1, 1), fontsize=12)

ax.set_title('Model Recall@20 Performance (Grouped by Dataset Sectors)', va='bottom', y=1.05, fontsize=20)
plt.tight_layout(rect=[0, 0, 0.82, 0.95]) # Adjust layout for legend and title

# Save with high DPI
plt.savefig('model_performance_polar_plot_with_separated_datasets.jpg', dpi=600)
