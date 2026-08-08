import numpy as np
import faiss

class VectorDB:
  def __init__(self,dimentions):
    self.dimentions = dimentions
    self.index =  faiss.IndexFlatIP(dimentions)

  def add_embeddings(self, embeddings):
    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)
    self.index.add(embeddings)

  def count(self):
        return self.index.ntotal
  
  def search(self, query_embedding, k=3):
    query_embedding = np.array([query_embedding]).astype("float32")
    faiss.normalize_L2(query_embedding)
    distances, indices = self.index.search(query_embedding, k)
    return distances, indices
  
  def save(self, path):
    faiss.write_index(self.index, path)

  @classmethod
  def load(cls, path):
    index = faiss.read_index(path)

    db = cls(index.d)
    db.index = index

    return db