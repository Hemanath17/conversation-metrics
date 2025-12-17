"""
Helper script to count Avatar turns in each conversation block.
This helps you create reference_responses.json with the correct number of responses.
"""

import sys
from main import parse_testing_docx

def count_avatar_turns(docx_path: str):
    """
    Count Avatar turns for each conversation block.
    """
    blocks = parse_testing_docx(docx_path)
    
    print("=" * 70)
    print("AVATAR TURNS COUNT FOR REFERENCE RESPONSES")
    print("=" * 70)
    print()
    
    counts = {}
    
    for block in blocks:
        key = f"{block.testing_id}|{block.role}"
        avatar_turns = [t for t in block.turns if t.speaker == "Avatar"]
        count = len(avatar_turns)
        counts[key] = count
        
        print(f"{key}:")
        print(f"  Avatar turns: {count}")
        print(f"  Issue: {block.issue}")
        if avatar_turns:
            print(f"  First Avatar turn preview: {avatar_turns[0].text[:80]}...")
        print()
    
    print("=" * 70)
    print("REFERENCE RESPONSES JSON TEMPLATE")
    print("=" * 70)
    print()
    print("{")
    for i, (key, count) in enumerate(counts.items()):
        comma = "," if i < len(counts) - 1 else ""
        print(f'  "{key}": [')
        for j in range(count):
            comma_inner = "," if j < count - 1 else ""
            print(f'    "Reference response {j+1} for {key.split(\"|\")[0]}"{comma_inner}')
        print(f"  ]{comma}")
    print("}")
    print()
    print("=" * 70)
    print("INSTRUCTIONS")
    print("=" * 70)
    print("1. Copy the JSON template above")
    print("2. Replace 'Reference response X' with actual ideal responses")
    print("3. Save as 'reference_responses.json'")
    print("4. Run evaluation with: --refs_json reference_responses.json")
    print("=" * 70)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python count_avatar_turns.py <path_to_docx>")
        print("Example: python count_avatar_turns.py Updatedprompt_testing.docx")
        sys.exit(1)
    
    docx_path = sys.argv[1]
    count_avatar_turns(docx_path)

