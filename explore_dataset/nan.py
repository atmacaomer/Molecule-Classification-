import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_fingerprints

def analyze_missing_values():
    print("\n--- Analyzing Missing Values (NaNs) ---")
    
    (_, y_train), _, (_, y_test) = load_fingerprints()
    y_all = np.concatenate([y_train, y_test], axis=0)
    
    num_molecules, num_tasks = y_all.shape
    
    nan_matrix = np.isnan(y_all)
    
    missing_percentages = np.mean(nan_matrix, axis=0) * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
  
    ax1.imshow(nan_matrix, aspect='auto', cmap='binary', interpolation='nearest')
    ax1.set_title(f'Sparsity Matrix (White = Missing/NaN)\nTotal Molecules: {num_molecules}')
    ax1.set_xlabel('Tasks (0-11)')
    ax1.set_ylabel('Molecules (Samples)')
    
    bars = ax2.bar(range(num_tasks), missing_percentages, color='#ff7f0e')
    ax2.set_title('Percentage of Missing Labels per Task')
    ax2.set_xlabel('Tasks')
    ax2.set_ylabel('Missing Data (%)')
    ax2.set_ylim(0, 100)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    
    for i, v in enumerate(missing_percentages):
        ax2.text(i, v + 1, f"{v:.1f}%", ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    analyze_missing_values()