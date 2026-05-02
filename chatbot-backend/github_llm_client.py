import requests
import json
import logging
import os
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv

# Load environment variables (GROQ_API_KEY)
load_dotenv()

logger = logging.getLogger(__name__)

class GitHubLLMClient:
    """
    Centralized client to interact with Groq API (OpenAI compatible).
    Includes automatic fallback mechanism for rate limits (429).
    """
    def __init__(self, token: Optional[str] = None, model_name: str = "llama-3.3-70b-versatile"):
        self.endpoint = "https://api.groq.com/openai/v1/chat/completions"
        self.model_name = model_name
        
        # Load primary and fallback tokens
        self.tokens = []
        if token:
            self.tokens.append(token)
        
        # Add primary from env if not already added
        env_primary = os.getenv("GROQ_API_KEY")
        if env_primary and env_primary not in self.tokens:
            self.tokens.append(env_primary)
            
        # Add fallback from env
        env_fallback = os.getenv("GROQ_API_KEY_FALLBACK")
        if env_fallback and env_fallback not in self.tokens:
            self.tokens.append(env_fallback)
            
        # Add legacy fallback from env
        env_legacy = os.getenv("GROQ_API_KEY_LEGACY")
        if env_legacy and env_legacy not in self.tokens:
            self.tokens.append(env_legacy)
            
        if not self.tokens:
            logger.error("[GroqLLMClient] No GROQ_API_KEY found in environment!")
            
        self.current_token_index = 0
        
    def _get_current_token(self) -> str:
        if not self.tokens:
            return ""
        return self.tokens[self.current_token_index % len(self.tokens)]

    def _switch_token(self):
        if len(self.tokens) > 1:
            self.current_token_index = (self.current_token_index + 1) % len(self.tokens)
            logger.info(f"[GroqLLMClient] Switching to API key #{self.current_token_index + 1} due to rate limit.")
            return True
        return False

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, max_tokens: int = 4000) -> tuple[Optional[str], Optional[Dict]]:
        """
        Standard generation format using separate system and user prompts.
        Returns: (content, usage_dict)
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
            
        return self._post(messages, temperature, max_tokens)

    def generate_single_prompt(self, prompt: str, temperature: float = 0.1, max_tokens: int = 4000) -> tuple[Optional[str], Optional[Dict]]:
        """
        Fallback for when prompts are not easily split into system/user.
        Returns: (content, usage_dict)
        """
        messages = [{"role": "user", "content": prompt}]
        return self._post(messages, temperature, max_tokens)

    def _post(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> tuple[Optional[str], Optional[Dict]]:
        max_retries = len(self.tokens)
        attempts = 0
        
        while attempts < max_retries:
            token = self._get_current_token()
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                "top_p": 0.9
            }
            
            try:
                response = requests.post(self.endpoint, headers=headers, json=payload, timeout=60.0)
                
                # Handle Rate Limit (Too Many Requests)
                if response.status_code == 429:
                    logger.warning(f"[GroqLLMClient] Rate limit hit (429) for key #{self.current_token_index + 1}")
                    
                    # Check if we should switch to GitHub Models fallback
                    if attempts >= max_retries - 1:
                        github_token = os.getenv("GITHUB_TOKEN")
                        if github_token and "inference.ai.azure.com" not in self.endpoint:
                            logger.info("⚠️ [CRITICAL FALLBACK] All Groq keys exhausted. Attempting GitHub Models API...")
                            self.endpoint = "https://models.inference.ai.azure.com/chat/completions"
                            self.tokens = [github_token]
                            self.current_token_index = 0
                            self.model_name = "Llama-3.3-70B-Instruct"
                            max_retries = 1
                            attempts = 0
                            continue
                    
                    if self._switch_token():
                        attempts += 1
                        continue
                    else:
                        logger.error("[GroqLLMClient] Rate limit hit and no fallback keys available.")
                        return None, None
                
                if response.status_code != 200:
                    # If we are on GitHub and hit an error, don't retry
                    if "inference.ai.azure.com" in self.endpoint:
                        logger.error(f"[GitHubModels] API Error {response.status_code}: {response.text}")
                        return None, None
                        
                    logger.error(f"[LLMClient] API Error {response.status_code}: {response.text}")
                    return None, None
                    
                result = response.json()
                usage = result.get("usage", {})
                
                if "choices" in result and len(result["choices"]) > 0:
                    content = result["choices"][0]["message"]["content"]
                    return content, usage
                
                logger.error("[GroqLLMClient] Unexpected response structure from API.")
                return None, usage
                
            except requests.exceptions.Timeout:
                logger.warning("[GroqLLMClient] Request timed out.")
                return None, None
            except Exception as e:
                logger.error(f"[GroqLLMClient] Request failed: {str(e)}")
                return None, None
            
            attempts += 1
            
        return None, None

def get_default_client() -> GitHubLLMClient:
    return GitHubLLMClient()
