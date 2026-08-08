from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    def embed_documents(self, chunks):
        return self.model.encode(
            [chunk.page_content for chunk in chunks],
            show_progress_bar=True
        )

    def embed_text(self, text):
        return self.model.encode(f"Represent this sentence for searching relevant passages: {text}")