"""Frozen baseline for sigmoid-gate: stock ttnn ops in FP32."""


def run(device, inputs):
    import ttnn
    x = ttnn.typecast(inputs['x'], ttnn.float32)
    g = ttnn.typecast(inputs['g'], ttnn.float32)
    return {'y': ttnn.multiply(x, ttnn.sigmoid(g))}
