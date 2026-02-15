import csv
import os


def save_summary(model_name, auc_score, file_path):
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Model", "Test_ROC_AUC"])
        writer.writerow([model_name, f"{auc_score:.4f}"])


def save_loss_log(model_name, losses, file_path):
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Model", "Epoch", "Loss"])
        for i, loss in enumerate(losses):
            writer.writerow([model_name, i + 1, f"{loss:.4f}"])
