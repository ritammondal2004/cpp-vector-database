import struct
import os

os.makedirs('data', exist_ok=True)

records = [
    (1, 4, [0.1, 0.2, 0.3, 0.4], 'Document one'),
    (2, 4, [1.0, 1.1, 1.2, 1.3], 'Document two'),
    (3, 4, [2.0, 2.1, 2.2, 2.3], 'Document three'),
]

with open('data/vectors.bin', 'wb') as f:
    for doc_id, dim, vec, text in records:
        f.write(struct.pack('<Q', doc_id))       # uint64
        f.write(struct.pack('<I', dim))          # uint32
        for v in vec:
            f.write(struct.pack('<f', v))        # floats
        text_b = text.encode('utf-8')
        f.write(struct.pack('<I', len(text_b))) # text length
        f.write(text_b)

print('Wrote data/vectors.bin with', len(records), 'records')
