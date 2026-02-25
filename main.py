from dotenv import load_dotenv
import os
load_dotenv()
from graph.workflow import app
def main():

    print(os.getenv("DEEPSEEK_API_KEY"))

if __name__  == "__main__":
    result = app.invoke(input={"question":"什么是agent memory"})
    print("Graph execution completed.")
    print(f"Result keys: {list(result.keys())}")
    print(f"Generation length: {len(result.get('generation', ''))}")
    # Safe print of generation (first 500 chars)
    gen = result.get('generation', '')
    safe_gen = gen.encode('utf-8', errors='replace').decode('utf-8')
    print(f"Generation preview: {safe_gen[:500]}...")