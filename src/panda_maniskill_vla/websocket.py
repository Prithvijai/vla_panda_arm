import websockets
import numpy as np
import io

def pack(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()

def unpack(message: bytes) -> dict:
    with np.load(io.BytesIO(message), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
    