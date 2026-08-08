from loader import load_documents
from chunker import split_documents
from embedding import Embedder
from vectordb import VectorDB
from retriever import Retriever
from generator import Generator
from dotenv import load_dotenv

load_dotenv()

documents = load_documents("PDF/Operational-Guidelines-of-PMAY-U.pdf")

chunks = split_documents(documents)
print(len(chunks))

embedder = Embedder()
embeddings = embedder.embed_documents(chunks)

db = VectorDB(embeddings.shape[1])

db.add_embeddings(embeddings)

print(f"Total chunks: {len(chunks)}")
print(f"Vectors stored: {db.count()}")

retriever = Retriever(embedder, db, chunks)
generator = Generator()

while True:
    question = input("\nAsk a question (type 'exit' to quit): ").strip()
    if question.lower() in ("exit", "quit"):
        break
    if not question:
        continue

    results = retriever.retrieve(question, k=5)

    print("Thinking and generating response...")

    answer = generator.generate(question, results)

    print("\n=== GENERATED ANSWER ===")
    print(answer)
    print("========================\n")