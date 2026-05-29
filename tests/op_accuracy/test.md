收集测试项：

/root/miniconda3/bin/python -m pytest --collect-only tests/op_accuracy

完整算子精度看护：

/root/miniconda3/bin/python -m pytest -q tests/op_accuracy

强看护范围说明：

公共 case matrix 覆盖 single-token、整 chunk、tail chunk、h0、grouped heads、随机 varlen pack、显式 varlen no-h0 和显式 varlen tail。新增 case 会被 cumsum/kkt/fused forward/fused h/fused backward 共享覆盖；backward 仍跳过 grouped-head case。

按算子单独跑：

/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cumsum.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_kkt_solve.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_fwd.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_h.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_bwd.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_group_reduce.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cp_warmup.py
/root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_cp_correct_h0.py
