"""Compatibility shim for old torch builds (e.g. 2.1.2) with newer diffusers.

Import this *before* importing diffusers on a server whose PyTorch predates
torch.uint1 / torch.xpu. It adds harmless aliases so the diffusers quantizer
and device helpers can import.
"""
import torch

for _bits in (1, 2, 3, 4, 5, 6, 7):
    _name = f"uint{_bits}"
    if not hasattr(torch, _name):
        setattr(torch, _name, torch.uint8)

if not hasattr(torch, "xpu"):
    torch.xpu = torch.cuda
