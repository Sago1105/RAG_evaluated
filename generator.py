import os
from google import genai

class Generator:
  def __init__(self):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable not set! "
                "Ensure load_dotenv() is called in main.py and your .env file exists."
            )
    
    self.client = genai.Client(api_key=api_key)

  def build_prompt(self, query, retrieved_chunks):
        context_text = "\n\n---\n\n".join(
            [f"Snippet:\n{chunk.page_content}" for chunk, _ in retrieved_chunks]
        )
        prompt = f"""You are a strict, factual assistant for Indian Government Schemes (PMAY-U).

Context Information:
{context_text}

User Question: {query}

Instructions:
1. Answer the question using ONLY the provided Context Information.
2. If the context does not contain enough information to answer the question, you must say EXACTLY: "I cannot answer this based on the provided documents."
3. Do not use any outside knowledge. Do not guess.
"""
        return prompt

  def generate(self, query, retrieved_chunks):
        prompt = self.build_prompt(query, retrieved_chunks)
        response = self.client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt,
        )
        return response.text