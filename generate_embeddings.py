import os
import struct
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer



load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

OUTPUT_FILE = os.getenv(
    "VECTOR_OUTPUT_FILE",
    "data/vectors.bin"
)



print(f"Loading model: {MODEL_NAME}")

model = SentenceTransformer(
    MODEL_NAME,
    token=HF_TOKEN
)


documents = [
    (1, "I love machine learning"),
    (2, "IIT Kharagpur is amazing"),
    (3, "Google hires software engineers")
]


# Generate Embeddings


texts = [text for _, text in documents]

print(f"Generating embeddings for {len(texts)} documents...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True
)


# ----------------------------

Path(os.path.dirname(OUTPUT_FILE)).mkdir(
    parents=True,
    exist_ok=True
)


with open(OUTPUT_FILE, "wb") as f:

    for (doc_id, text), vector in zip(documents, embeddings):

        vector = vector.tolist()

        if not vector:
            raise ValueError(
                f"Empty embedding for document {doc_id}"
            )

        text_bytes = text.encode("utf-8")

        # uint64 doc_id
        f.write(struct.pack("Q", doc_id))

        # uint32 vector dimension
        f.write(struct.pack("I", len(vector)))

        # float embedding values
        f.write(
            struct.pack(
                f"{len(vector)}f",
                *vector
            )
        )

        # uint32 metadata length
        f.write(
            struct.pack(
                "I",
                len(text_bytes)
            )
        )

        # metadata bytes
        f.write(text_bytes)

        print(
            f"Saved Doc {doc_id} "
            f"(dim={len(vector)})"
        )

print(f"\nSuccessfully saved embeddings to {OUTPUT_FILE}")