# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]


def not_implemented(op_name: str):
    raise NotImplementedError(
        f"Ampere backend skeleton exists, but {op_name} is not implemented yet."
    )
