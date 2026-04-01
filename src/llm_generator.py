import os
import re
from typing import Dict, List, Optional, Any
from litellm import completion

class LLMDataConverter:
    """
    Implements Section 7: Converting Household Binary Features into Descriptive Text.
    Supports both a Hybrid Pipeline (using pre-constructed deterministic facts)
    and a Hands-Off Pipeline (interpreting raw dictionaries + questions).
    """
    def __init__(self, model_name: str = "gpt-4o-mini"):
        """
        Uses litellm to call out to any provider (OpenAI, Anthropic, etc).
        Defaults to gpt-4o-mini for cost-efficiency and speed.
        Requires appropriate API keys to be set in the environment (e.g., OPENAI_API_KEY).
        """
        self.model_name = model_name

    def passes_guardrails(self, generated_text: str) -> bool:
        """
        Section 7.3 Guardrails and Validation
        """
        # A simple check: if we explicitly asked it not to hallucinate numbers, 
        # we might want to verify. For now, we rely on the LLM's instruction following.
        return True

    # =========================================================================
    # APPROACH 1: HYBRID PIPELINE
    # =========================================================================
    def convert_hybrid_approach(self, w_i_string: str) -> Optional[str]:
        """
        Takes the pre-constructed deterministic string W_i and asks the LLM
        to rewrite it into a short natural paragraph.
        """
        prompt = f"""You are a helpful data assistant. Your job is to rewrite a structured household record into a natural, easy-to-read descriptive paragraph.

Rules:
1. Use ONLY the facts provided in the input string. Do not infer, guess, or add external details.
2. If a value says 'nan' or 'unknown' or 'Inap.', simply omit it.
3. Keep the output to 3-5 sentences, plain language, no judgment.
4. Do not list numbers as bullet points. Weave them into the narrative naturally.

Input Record:
{w_i_string}

Description:"""

        try:
            response = completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0, # Low temperature to prevent hallucinations
                max_tokens=250
            )
            
            generated_text = response.choices[0].message.content.strip()
            
            if self.passes_guardrails(generated_text):
                return generated_text
            else:
                return w_i_string # Fallback
                
        except Exception as e:
            print(f"LLM API Error: {e}")
            return w_i_string

    # =========================================================================
    # APPROACH 2: HANDS-OFF PIPELINE
    # =========================================================================
    def convert_hands_off_approach(self, raw_data_dict: Dict[str, Any], questions_dict: Dict[str, str], codebook_dict: Dict[str, Dict[Any, str]]) -> Optional[str]:
        """
        Takes raw dictionaries and codebooks and asks the LLM to interpret them.
        
        Args:
            raw_data_dict: A dictionary of variable names to their raw values (e.g., {"V123": 1})
            questions_dict: A dictionary mapping variables to the survey question asked (e.g., {"V123": "What is your main occupation?"})
            codebook_dict: A dictionary mapping variables to their value meanings (e.g., {"V123": {1: "Software Developer", 2: "Teacher"}})
        """
        
        # Construct the context for the LLM
        context_lines = []
        for var, value in raw_data_dict.items():
            question = questions_dict.get(var, f"What is the status of {var}?")
            # Try to get the semantic meaning
            meaning = codebook_dict.get(var, {}).get(value, str(value))
            
            context_lines.append(f"Q: {question}\nA: {meaning}")
            
        context_str = "\n\n".join(context_lines)
        
        prompt = f"""You are an expert survey data analyst. You are given a list of survey questions and the respondent's answers.
Your job is to write a short, natural paragraph describing the household based on these answers.

Rules:
1. Use ONLY the answers provided. Do not infer or add details.
2. If an answer indicates "Not applicable" or "Missing" or similar, do not mention it in the summary.
3. Write a cohesive paragraph, not a list.

Survey Q&A:
{context_str}

Summary:"""

        try:
            response = completion(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=250
            )
            
            generated_text = response.choices[0].message.content.strip()
            return generated_text
                
        except Exception as e:
            print(f"LLM API Error: {e}")
            return str(context_lines)
