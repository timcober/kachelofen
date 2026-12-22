"""Supply one input pair and the expected words for buffers 16 and 17."""


def emulate(x, y):
    return x + y, x - y


if __name__ == '__main__':
    print(7, 2, *emulate(7, 2))
