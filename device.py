import torch

torch.zeros(1).cuda()
device='cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")