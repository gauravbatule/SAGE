"""Quick training launcher — initializes CUDA first to grab memory."""
import torch, gc, sys

gc.collect()
torch.cuda.empty_cache()
torch.cuda.init()
f, t = torch.cuda.mem_get_info()
print(f"GPU free: {f/1e6:.0f} MB / {t/1e6:.0f} MB")

# Pre-allocate a small tensor to establish CUDA context
_ = torch.zeros(1, device="cuda")

sys.argv = ["train", "--epochs", "5", "--batch-size", "8", "--lr", "6e-4"]

from sage.train import main
main()
