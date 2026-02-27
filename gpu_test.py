import torch

if torch.cuda.is_available():
    print(f"GPU is available! Found {torch.cuda.device_count()} GPU(s).")
    for i in range(torch.cuda.device_count()):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
    print("PyTorch Version:", torch.__version__)
else:
    print("GPU is NOT available.")
