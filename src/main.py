import sys
import os
from dotenv import load_dotenv
from .agents import research_agent, summarizer_agent

load_dotenv()

def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Enter your research question: ")

    # Step 1: Gather info
    research_agent(query)

    # Step 2: Summarize
    answer = summarizer_agent(query)

    print("\n--- Final Answer ---")
    print(answer)

if __name__ == "__main__":
    main()
