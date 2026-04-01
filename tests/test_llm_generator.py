import sys
import os
import pandas as pd
from pprint import pprint

# Ensure src is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_generator import LLMDataConverter

def test_hybrid_approach():
    print("========================================")
    print("TESTING APPROACH 1: HYBRID PIPELINE")
    print("========================================")
    
    converter = LLMDataConverter(model_name="gpt-4o-mini")
    
    # Load sample W_i strings from deterministic data
    try:
        df = pd.read_csv("wi_deterministic.csv", nrows=2)
        samples = df["Wi_Deterministic"].tolist()
        
        for i, sample in enumerate(samples):
            print(f"\n--- Sample {i+1} Original W_i ---")
            print(sample)
            
            print(f"\n--- Sample {i+1} LLM Generation ---")
            generated = converter.convert_hybrid_approach(sample)
            print(generated)
            
    except Exception as e:
        print(f"Error loading deterministic data: {e}")

def test_hands_off_approach():
    print("\n========================================")
    print("TESTING APPROACH 2: HANDS-OFF PIPELINE")
    print("========================================")
    
    converter = LLMDataConverter(model_name="gpt-4o-mini")
    
    # Mock some raw PSID data, questions, and codebook for a single household
    raw_data = {
        "V123": 1,
        "V124": 3,
        "V125": 50000,
        "V126": 0
    }
    
    questions = {
        "V123": "What is the employment status of the Household Head?",
        "V124": "What is the highest level of education completed by the Head?",
        "V125": "What was the total family income in the previous calendar year?",
        "V126": "Did the household receive Food Stamps (SNAP) last month?"
    }
    
    # Codebook mapping actual values to their text meanings
    codebook = {
        "V123": {1: "Working now", 2: "Looking for work", 3: "Retired"},
        "V124": {1: "Less than High School", 2: "High School Diploma", 3: "College Degree", 4: "Postgraduate"},
        "V125": {}, # Continuous variables just use their raw value if missing from codebook
        "V126": {0: "No", 1: "Yes", 5: "Refused to answer"}
    }
    
    print("\n--- Input Data ---")
    print(f"Raw Variables: {raw_data}")
    
    print("\n--- LLM Generation ---")
    generated = converter.convert_hands_off_approach(raw_data, questions, codebook)
    print(generated)

if __name__ == "__main__":
    test_hybrid_approach()
    test_hands_off_approach()
