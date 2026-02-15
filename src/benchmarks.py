import torch
from sklearn.metrics import roc_auc_score
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import time

# Import custom modules
from src.data_loader import get_gnn_loaders, load_fingerprints
from src.gnn_models import GCN, GAT, GIN
from src.save_results import save_summary, save_loss_log


def save_training_times(time_info: dict):
    with open("training_times.txt", "w") as f:
        for model, duration in time_info.items():
            f.write(f"{model} : {duration:.2f}\n")


def evaluate_gnn(model, loader):
    model.eval()
    y_true, y_scores = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            out = model(batch.x, batch.edge_index, batch.batch)
            y_true.append(batch.y.cpu().numpy())
            y_scores.append(torch.sigmoid(out).cpu().numpy())

    y_true = np.concatenate(y_true)
    y_scores = np.concatenate(y_scores)

    aucs = []
    for i in range(12): 
        mask = ~np.isnan(y_true[:, i])
        if mask.any():
            aucs.append(roc_auc_score(y_true[mask, i], y_scores[mask, i]))
    return np.mean(aucs)


def benchmark_gnn_models(gnn_configs, test_loader, epochs=50, lr=0.001, time_log=None, benchmark_id=None):
    if time_log is None:
        time_log = {}

    for name, model in gnn_configs:
        print(f"\n--- Training {name} ---")
        loss_values = model.fit(epochs=epochs, lr=lr)
        
        start_time = time.time()
        loss_values = model.fit(epochs=epochs, lr=lr)
        end_time = time.time()
        
        time_log[name] = end_time - start_time
        
        score = evaluate_gnn(model, test_loader)

        print(f"{name} Test ROC-AUC: {score:.4f}")
        if benchmark_id is not None:
            save_loss_log(name, loss_values, f"results/{benchmark_id}_losses")
            save_summary(name, score, f"results/{benchmark_id}_score")
    
    return time_log


def benchmark_classical(model_class, model_params, name, benchmark_id=None):
    print(f"\n--- Training {name} ---")
    (xtrain, ytrain), _, (xtest, ytest) = load_fingerprints()

    task_aucs = []
    
    # Timing total training for all 12 tasks
    start_time = time.time()
    
    for i in range(12):
        train_mask = ~np.isnan(ytrain[:, i])
        test_mask = ~np.isnan(ytest[:, i])

        model = model_class(**model_params)
        model.fit(xtrain[train_mask], ytrain[train_mask, i])

        # Predict probabilities for the positive class
        probs = model.predict_proba(xtest[test_mask])[:, 1]
        score = roc_auc_score(ytest[test_mask, i], probs)
        task_aucs.append(score)
        print(f"Task {i} {name} ROC-AUC: {score:.4f}")

    end_time = time.time()
    avg_auc = np.mean(task_aucs)
    print(f">> {name} Average ROC-AUC: {avg_auc:.4f}")
    if benchmark_id is not None:
        save_summary(name, avg_auc, f"results/{benchmark_id}_score")

    return avg_auc, end_time - start_time


def benchmark_all(test_models="12345", hidden_channels=64, num_layers=2, epochs=50, lr=0.001, benchmark_id=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    time_log = {}

    test_rf = "1" in test_models
    test_xgb = "2" in test_models
    test_gcn = "3" in test_models
    test_gat = "4" in test_models
    test_gin = "5" in test_models

    if test_rf:
        rf_avg, duration = benchmark_classical(
            RandomForestClassifier,
            {'n_estimators': 100, 'n_jobs': -1},
            "RandomForest",
            benchmark_id=benchmark_id
        )
        time_log["RandomForest"] = duration

    if test_xgb:
        xgb_avg, duration = benchmark_classical(
            XGBClassifier,
            {'n_estimators': 100, 'learning_rate': 0.1, 'tree_method': 'hist'},
            "XGBoost",
            benchmark_id=benchmark_id
        )
        time_log["XGBoost"] = duration

    train_loader, val_loader, test_loader = get_gnn_loaders(batch_size=64)
    gnn_configs = []
    
    if test_gcn: gnn_configs.append(("GCN", GCN(train_loader, val_loader, hidden_channels=hidden_channels, num_layers=num_layers)))
    if test_gat: gnn_configs.append(("GAT", GAT(train_loader, val_loader, hidden_channels=hidden_channels, num_layers=num_layers)))
    if test_gin: gnn_configs.append(("GIN", GIN(train_loader, val_loader, hidden_channels=hidden_channels, num_layers=num_layers)))
    
    if gnn_configs:
        benchmark_gnn_models(gnn_configs, test_loader, epochs=epochs, lr=lr, time_log=time_log, benchmark_id=benchmark_id)

    save_training_times(time_log)


if __name__ == "__main__":
    benchmark_all(
        test_models=input("1. RF\n2. XGB\n3. GCN\n4. GAT\n5. GIN\nChoose Models To Test (You can type multiple options): "),
        hidden_channels=int(input("Number of Hidden Channels (Default: 64): ")),
        num_layers=int(input("Number of Layers (Default: 2): ")),
        epochs=int(input("Number of Epochs (Default: 50): ")),
        lr=float(input("Learning Rate (Default: 0.001): "))
    )