
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
import torch

print("=" * 55)
print("SENTIMENT ROBUSTNESS RESEARCH")
print("=" * 55)

print("Python:", sys.version)
print("Platform:", platform.platform())
print("Architecture:", platform.machine())

print("\nLibrary versions:")
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)

print("\nApple Silicon GPU:")
print("MPS available:", torch.backends.mps.is_available())
print("MPS built:", torch.backends.mps.is_built())

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("\nSelected device:", device)

x = torch.rand(1000, 1000, device=device)
y = torch.matmul(x, x)

print("Tensor operation successful:", y.shape)

print("\nEnvironment validation completed.")
