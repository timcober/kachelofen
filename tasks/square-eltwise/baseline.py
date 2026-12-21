"""Frozen baseline for square-eltwise: typecast to FP32, then the stock square
(each BF16 square is exact in FP32)."""


def run(device, inputs):
    import ttnn
    return {'y': ttnn.square(ttnn.typecast(inputs['x'], ttnn.float32))}
