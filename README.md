# Conversation Evaluation Metrics System

A comprehensive NLP evaluation system for assessing conversation quality across three therapeutic roles: ABA Therapist, School Social Worker, and Speech Pathologist.

## Features

### Comprehensive NLP Metrics
- **Reference-based metrics** (require reference responses):
  - BERTScore F1: Semantic similarity
  - ROUGE-1, ROUGE-2, ROUGE-L: Overlap-based evaluation
  - BLEU Score: N-gram precision
  - METEOR Score: Semantic similarity with synonyms
  - Semantic Similarity: Sentence transformer embeddings

- **Conversation quality metrics**:
  - Turn Relevance: TF-IDF cosine similarity between Kid and Avatar turns
  - Empathy Presence: Detection of empathetic language
  - Emotion Alignment: Accuracy of emotion recognition and response
  - Sentiment Alignment: Sentiment appropriateness

- **Role-specific metrics**:
  - Role Strategy Score: Weighted evaluation based on role-specific strategies
  - Article Alignment: Comparison with research article recommendations

- **Safety and appropriateness**:
  - Autism Safety: Predictability and sensory-safety scoring
  - Readability Score: Flesch Reading Ease
  - Response Length Appropriateness: Optimal length scoring
  - Topic Coherence: Relevance to stated issue
  - Goal Completion: Binary completion indicator

### Article Integration
- Extracts strategies and techniques from research article PDFs or URLs
- Dynamically builds scoring rubrics based on article content
- Compares conversation responses with article recommendations

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Auto-Detect from Research Data Folder (Easiest)

If you have organized your articles in folders by role:

```bash
python main.py --docx Updatedprompt_testing.docx --research_data_dir "research data"
```

The system will automatically:
- Find all PDFs in `research data/ABA/` for ABA Therapist
- Find all PDFs in `research data/Social worker/` for School Social Worker
- Find all PDFs in `research data/Speech pathologist/` for Speech Pathologist
- Combine multiple PDFs per role if present

See `RESEARCH_DATA_USAGE.md` for details.

### Basic Usage (Single Article for All Roles)

```bash
python main.py --docx Updatedprompt_testing.docx --article research_article.pdf
```

### Multiple Articles (One Per Role) - Recommended

Create a JSON config file (see `articles_config_template.json`):

```json
{
  "ABA Therapist": "articles/aba_research.pdf",
  "School Social Worker": "articles/ssw_research.pdf",
  "Speech Pathologist": "articles/speech_research.pdf"
}
```

Then run:
```bash
python main.py --docx Updatedprompt_testing.docx --articles_config articles_config.json
```

### Individual Article Arguments

```bash
python main.py \
  --docx Updatedprompt_testing.docx \
  --article_aba aba_article.pdf \
  --article_ssw ssw_article.pdf \
  --article_speech speech_article.pdf
```

### With Reference Responses

Create a JSON file with reference responses (see `reference_responses_template.json`):

```bash
python main.py --docx Updatedprompt_testing.docx --articles_config articles_config.json --refs_json reference_responses.json
```

### View Scoring Rubric

```bash
python main.py --show_rubric
```

### Full Options

```bash
python main.py \
  --docx Updatedprompt_testing.docx \
  --article research_article.pdf \
  --out_csv metrics_output.csv \
  --out_json metrics_output.json \
  --refs_json reference_responses.json \
  --show_rubric
```

## Input Format

### DOCX File Structure
The DOCX file should contain conversation blocks in the following format:

```
TESTING 1 - Bullying at school

ABA Therapist:
Avatar 10:15
[Avatar response text]

Kid 10:16
[Kid response text]

Avatar 10:17
[Avatar response text]
...
```

### Article Input
You can provide articles in three ways:

1. **Single Article** (`--article`): One article for all roles
2. **JSON Config** (`--articles_config`): Map each role to its article (recommended)
3. **Individual Arguments** (`--article_aba`, `--article_ssw`, `--article_speech`): Separate arguments per role

**Article formats**:
- **PDF file**: Local path to PDF file
- **URL**: HTTP/HTTPS URL to PDF file (will be downloaded)

See `ARTICLES_GUIDE.md` for detailed instructions.

### Reference Responses (Optional)
JSON file mapping conversation blocks to reference responses:

```json
{
  "TESTING 1|ABA Therapist": [
    "Reference response 1",
    "Reference response 2"
  ],
  "TESTING 1|School Social Worker": [
    "Reference response 1",
    "Reference response 2"
  ]
}
```

## Output

### CSV Output
Contains all metrics for each conversation block plus aggregated scores by role.

### JSON Output
Detailed output including:
- Summary statistics
- Role performance summaries
- Article keywords extracted
- Rubrics used
- All metrics for each conversation

## Scoring Rubric

### Overall Metrics (All Roles)
- **0.9-1.0**: Excellent performance
- **0.7-0.9**: Good performance
- **0.4-0.7**: Moderate performance
- **<0.4**: Needs improvement

### Role-Specific Strategies

#### ABA Therapist
- Practice/Rehearsal (weight: 1.0)
- Prompting (weight: 0.8)
- Reinforcement (weight: 0.8)

#### School Social Worker
- Validation (weight: 1.0)
- Advocacy/Support (weight: 1.0)
- Planning (weight: 0.7)

#### Speech Pathologist
- Communication Modeling (weight: 1.0)
- Scaffolding (weight: 0.8)
- Functional Language (weight: 0.7)

## Dependencies

See `requirements.txt` for full list. Key dependencies:
- pandas
- python-docx
- bert-score
- rouge-score
- nltk
- sentence-transformers
- scikit-learn
- pymupdf

## Notes

- Some metrics require reference responses to compute (BERTScore, ROUGE, BLEU, METEOR)
- If reference responses are not provided, these metrics will show NaN
- The system gracefully handles missing optional dependencies
- Article extraction uses pattern matching and keyword extraction
- Rubrics are dynamically built from article content with fallback to defaults

