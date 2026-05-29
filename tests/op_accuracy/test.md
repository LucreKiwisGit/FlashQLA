收集测试项：

/root/miniconda3/bin/python -m pytest --collect-only tests/op_accuracy

完整算子精度看护：

/root/miniconda3/bin/python -m pytest -q tests/op_accuracy

按算子单独跑：

/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cumsum.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_kkt_solve.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_fwd.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_h.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_bwd.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_group_reduce.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cp_warmup.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cp_correct_h0.py