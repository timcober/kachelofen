"""Frozen baseline for residual-add-fp32: stock ttnn.add in FP32."""


def run(device, inputs):
    import ttnn
    return {'y': ttnn.add(inputs['a'], inputs['b'])}
