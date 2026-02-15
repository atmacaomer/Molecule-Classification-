from src.benchmarks import benchmark_all


def main():
    print("\nClassical Models:")
    benchmark_all(test_models="12", benchmark_id="classical")

    print("\nGNNs:")
    benchmark_all(test_models="345", benchmark_id="gnn_standard")

    print("\n4 Layers:")
    benchmark_all(test_models="345", num_layers=4, benchmark_id="gnn_4layers")

    print("\n128 Hidden Channels:")
    benchmark_all(test_models="345", hidden_channels=128, benchmark_id="gnn_128channels")

    print("\n100 Epochs - 0.0002 LR:")
    benchmark_all(test_models="345", lr=0.0002, epochs=100, benchmark_id="gnn_epochs_lr")

    print("\nAll Configs:")
    benchmark_all(test_models="345", num_layers=4, hidden_channels=128, lr=0.0002, epochs=100, benchmark_id="gnn_all_config")


if __name__ == "__main__":
    main()
