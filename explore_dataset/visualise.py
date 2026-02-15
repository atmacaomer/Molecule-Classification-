import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_fingerprints

def visualize_class_imbalance():
    print("\n--- Analyzing Class Imbalance (Tox21) ---")
    
    # Load all labels (Train + Test combined to see the full picture)
    (_, y_train), _, (_, y_test) = load_fingerprints()
    y_all = np.concatenate([y_train, y_test], axis=0)
    
    n_tasks = y_all.shape[1]
    task_stats = []

    # Calculate counts for each task
    for i in range(n_tasks):
        # valid_labels excludes NaNs
        valid_labels = y_all[:, i][~np.isnan(y_all[:, i])]
        
        n_pos = np.sum(valid_labels == 1)
        n_neg = np.sum(valid_labels == 0)
        total = n_pos + n_neg
        
        ratio = n_pos / total if total > 0 else 0
        
        task_stats.append({
            'task_id': i,
            'pos': n_pos,
            'neg': n_neg,
            'ratio': ratio
        })
        
        print(f"Task {i:2d}: {n_pos:4d} Positives | {n_neg:5d} Negatives | Ratio: {ratio:.1%}")

    # --- Plotting ---
    tasks = np.arange(n_tasks)
    positives = [d['pos'] for d in task_stats]
    negatives = [d['neg'] for d in task_stats]

    plt.figure(figsize=(12, 6))
    
    # Create stacked bar chart
    plt.bar(tasks, negatives, label='Negative (Non-Toxic)', color='#1f77b4', alpha=0.7)
    plt.bar(tasks, positives, bottom=negatives, label='Positive (Toxic)', color='#d62728')

    plt.xlabel('Tox21 Tasks (0-11)')
    plt.ylabel('Number of Molecules')
    plt.title('Class Imbalance per Task in Tox21 Dataset')
    plt.xticks(tasks, [f'Task {i}' for i in tasks])
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Add text labels on top of the positive bars
    for i in range(n_tasks):
        plt.text(i, negatives[i] + positives[i] + 100, 
                 f"{task_stats[i]['ratio']:.1%}", 
                 ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_class_imbalance()