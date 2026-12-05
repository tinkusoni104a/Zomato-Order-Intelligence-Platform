import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "google/gemma-4-31b-it:free"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)


def ask_llm(prompt: str, system: str = "You are a helpful assistant.",
            max_tokens: int = 500, temperature: float = 0.2) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=60,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    print(ask_llm("Say hello in one sentence."))