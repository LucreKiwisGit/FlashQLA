import os
import sys

import pytest
import torch


TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires a CUDA GPU")


@pytest.fixture(autouse=True)
def require_cuda(request):
    if request.node.get_closest_marker("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is required for FlashQLA operator accuracy tests")
