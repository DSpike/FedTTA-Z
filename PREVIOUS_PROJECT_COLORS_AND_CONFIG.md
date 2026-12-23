# Previous Project Colors and Configuration

## Colors Used in Previous Project

### Zero-Day Performance Comparison Plot
- **Base Model bars:** `'skyblue'` (light blue)
- **TTT Model bars:** `'lightcoral'` (light red/salmon)
- **Bar edge:** `edgecolor='black'`, `linewidth=0.5`
- **Improvement annotations:** `'lightgreen'` (for positive improvements)
- **Footnote box:** `facecolor='lightyellow'`, `alpha=0.8`, `edgecolor='black'`, `linewidth=0.5`

### Base Model Performance Bar Chart
- **Colors (hex):** `['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']`
  - Accuracy: `#2E86AB` (blue)
  - F1-Score: `#A23B72` (purple/magenta)
  - Precision: `#F18F01` (orange)
  - Recall: `#C73E1D` (red)
- **Bar edge:** `edgecolor='black'`, `linewidth=1.5`

### Confusion Matrix
- **Colormap:** `cmap=plt.cm.Greens` or `cmap='Greens'`
- **Text colors:** White text if value > threshold, black otherwise
- **Metrics box:** `facecolor='wheat'`, `alpha=0.8`

## Configuration from Confusion Matrix (to apply to bar charts)

### IEEE Standard Styling:
```python
# Spines configuration
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(0.5)
ax.spines['bottom'].set_linewidth(0.5)

# Tick parameters
ax.tick_params(axis='both', which='major', labelsize=10)

# Save settings
plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white', 
           edgecolor='none', pad_inches=0.1)
```

### Font Settings:
- **Font family:** `'Times New Roman'` (IEEE standard)
- **Title fontsize:** 13-16 (depending on plot type)
- **Label fontsize:** 11-12
- **Tick label fontsize:** 10
- **Legend fontsize:** 10
