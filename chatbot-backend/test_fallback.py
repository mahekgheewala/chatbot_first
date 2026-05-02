import os
import sys
import logging

# Add current directory to path so we can import github_llm_client
sys.path.append(os.getcwd())

from github_llm_client import GitHubLLMClient

# Setup logging to see the switch/load messages
logging.basicConfig(level=logging.INFO)

def test_client_initialization():
    print("Testing GitHubLLMClient initialization with fallback...")
    client = GitHubLLMClient()
    
    print(f"Number of tokens loaded: {len(client.tokens)}")
    for i, token in enumerate(client.tokens):
        # Masking for security
        masked = token[:6] + "..." + token[-4:] if token else "None"
        print(f"Token {i+1}: {masked}")
    
    if len(client.tokens) >= 2:
        print("✅ SUCCESS: Both primary and fallback tokens loaded.")
    else:
        print("❌ FAILURE: Could not load both tokens. Check .env file.")

if __name__ == "__main__":
    test_client_initialization()
