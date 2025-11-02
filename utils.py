import os
import numpy as np #python -m pip install numpy
import torch #python -m pip install torch
from datetime import datetime

def save_model_package(model, mean, std, ticker_symbol, folder="saved_models"):
    """
    Save trained model weights + normalization info + metadata to disk.
    """
    os.makedirs(folder, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{ticker_symbol}_lstm_{timestamp}"
    
    model_path = os.path.join(folder, f"{base_name}.pth")
    params_path = os.path.join(folder, f"{base_name}_norm.npz")
    meta_path = os.path.join(folder, f"{base_name}_meta.txt")
    
    # save the model weights
    torch.save(model.state_dict(), model_path)
    
    # save the normalization parameters
    np.savez(params_path, mean=mean, std=std)
    
    # save the metadata for traceability
    with open(meta_path, "w") as f:
        f.write(f"Ticker: {ticker_symbol}\n")
        f.write(f"Saved: {timestamp}\n")
        f.write(f"Model path: {model_path}\n")
        f.write(f"Mean: {mean:.6f}, Std: {std:.6f}\n")
    
    print(f"✅ Model package saved to: {folder}/")
    print(f" - Weights: {model_path}")
    print(f" - Norm params: {params_path}")
    print(f" - Metadata: {meta_path}")
    return model_path, params_path, meta_path

def load_model_package(model_class, model_file, norm_file):
    """
    Load model weights and normalization parameters for forecasting.
    """
    # recreate the model architecture
    model = model_class()
    
    # load the trained weights
    model.load_state_dict(torch.load(model_file, map_location=torch.device("cpu")))
    model.eval()
    
    # load the normalization info
    params = np.load(norm_file)
    mean = params["mean"].item()
    std = params["std"].item()
    
    print(f"✅ Model and normalization parameters loaded.")
    return model, mean, std
