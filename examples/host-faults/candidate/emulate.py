import numpy as np


def emulate(x):
    y = x.copy()
    y[:, -1] = 0
    z = -x
    return {'y': y, 'z': z}
