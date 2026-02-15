import subprocess
import sys
import importlib

''' 
    ---- REMEMBER TO UPDATE THESE AS NEEDED! ----
''' 

required = {
    "torch": "torch",
    "torch_geometric": "torch-geometric",
    "rdkit": "rdkit",
    "xgboost": "xgboost",
    "numpy": "numpy",
    "pickle": "pickle",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib"
}


def check_and_install_dependencies():

    missing = []
    for module_name, pip_name in required.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)

    if not missing:
        return

    print(f"Missing packages: {', '.join(missing)}")
    choice = input("Install these now? (y/n): ").lower().strip()
    
    if choice == 'y':
        for pkg in missing:
            print(f"Installing {pkg}...")
            # -m pip ensures we use the pip instance tied to THIS python binary
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
    else:
        print("Installation aborted. The program will likely crash.")
        sys.exit(1)


if __name__ == "__main__":
    check_and_install_dependencies()
