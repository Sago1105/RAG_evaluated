class Retriever:

    def __init__(self, embedder, vector_db, chunks):
        self.embedder = embedder
        self.vector_db = vector_db
        self.chunks = chunks

    def retrieve(self, question, k=5):
      query_embedding = self.embedder.embed_text(question)

      scores, indices = self.vector_db.search(query_embedding, k)

      results = [
            (self.chunks[i], float(scores[0][j]))
            for j, i in enumerate(indices[0])
        ]

      return results