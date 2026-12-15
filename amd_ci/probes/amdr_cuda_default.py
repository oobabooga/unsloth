"""pytest plugin: create tensors and modules on the GPU by default (run CPU-written tests on the device)."""
import torch


def pytest_configure(config):
    if torch.cuda.is_available():
        torch.set_default_device("cuda")
