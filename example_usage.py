"""
Example usage script for the conversation evaluation metrics system.
"""

import json
from main import evaluate, print_scoring_rubric

# Example 1: Basic evaluation without reference responses
def example_basic():
    print("=" * 60)
    print("Example 1: Basic Evaluation")
    print("=" * 60)
    
    docx_path = "Updatedprompt_testing.docx"
    article_path = "research_article.pdf"  # Replace with your article path or URL
    
    df, debug = evaluate(docx_path, article_path)
    
    print("\nMetrics DataFrame:")
    print(df.to_string(index=False))
    
    print("\nRole Summaries:")
    for role, summary in debug["role_summaries"].items():
        print(f"\n{role}:")
        for metric, value in summary.items():
            if not pd.isna(value):
                print(f"  {metric}: {value:.3f}")

# Example 2: Evaluation with reference responses
def example_with_references():
    print("\n" + "=" * 60)
    print("Example 2: Evaluation with Reference Responses")
    print("=" * 60)
    
    # Create reference responses dictionary
    reference_responses = {
        ("TESTING 1", "ABA Therapist"): [
            "I hear you're feeling upset. Let's practice how you can respond.",
            "That's a great plan! Remember to count to three before responding.",
            "You're doing really well. I'm proud of you."
        ],
        ("TESTING 1", "School Social Worker"): [
            "Your feelings are completely valid. That sounds really tough.",
            "You're not alone. We can find someone at school to support you.",
            "Let's create a plan together. What would you like to try?"
        ],
        ("TESTING 1", "Speech Pathologist"): [
            "One way you could respond is: 'I need a break, please.'",
            "Let's practice that phrase together. Would you like to try?",
            "Great job expressing yourself! Keep practicing."
        ]
    }
    
    docx_path = "Updatedprompt_testing.docx"
    article_path = "research_article.pdf"
    
    df, debug = evaluate(docx_path, article_path, reference_responses)
    
    print("\nMetrics with Reference-based Scores:")
    print(df[["testing_id", "role", "BERTScore F1", "ROUGE-1", "BLEU Score"]].to_string(index=False))

# Example 3: Load reference responses from JSON
def example_from_json():
    print("\n" + "=" * 60)
    print("Example 3: Load References from JSON")
    print("=" * 60)
    
    # Load from JSON file
    with open("reference_responses.json", "r") as f:
        refs_data = json.load(f)
    
    # Convert to proper format
    reference_responses = {}
    for key, value in refs_data.items():
        if "|" in key:
            test_id, role = key.split("|", 1)
            reference_responses[(test_id.strip(), role.strip())] = value
    
    docx_path = "Updatedprompt_testing.docx"
    article_path = "research_article.pdf"
    
    df, debug = evaluate(docx_path, article_path, reference_responses)
    
    print("\nFull Results:")
    print(df.to_string(index=False))

# Example 4: Show scoring rubric
def example_rubric():
    print("\n" + "=" * 60)
    print("Example 4: Scoring Rubric")
    print("=" * 60)
    print_scoring_rubric()

if __name__ == "__main__":
    import pandas as pd
    
    print("Conversation Evaluation Metrics - Example Usage")
    print("=" * 60)
    
    # Uncomment the example you want to run:
    # example_basic()
    # example_with_references()
    # example_from_json()
    example_rubric()
    
    print("\n" + "=" * 60)
    print("To run full evaluation, use:")
    print("python main.py --docx Updatedprompt_testing.docx --article research_article.pdf")
    print("=" * 60)

