import json
import re
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu

def extract_answer_from_text(text):
    """Extract answer from <answer></answer> tags."""
    if not text:
        return None
    
    # Find content between <answer> and </answer> tags
    pattern = r'<answer>(.*?)</answer>'
    matches = re.findall(pattern, text, re.DOTALL)
    
    if matches:
        # Return the last match (in case there are multiple)
        return matches[-1].strip()
    return None

def normalize_image_path(path):
    """Normalize image path for matching."""
    if isinstance(path, list) and len(path) > 0:
        path = path[0]
    
    if isinstance(path, dict) and 'path' in path:
        path = path['path']
    
    return path.strip() if path else None

def load_ground_truth(jsonl_file):
    """Load ground truth data from JSONL file."""
    ground_truth = {}
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                
                # Extract image path
                image_path = normalize_image_path(item.get('images', []))
                if not image_path:
                    continue
                
                # Find the gpt conversation and extract answer (ground truth)
                conversations = item.get('conversations', [])
                gpt_answer = None
                
                for conv in conversations:
                    if conv.get('from') == 'gpt':
                        gpt_text = conv.get('value', '')
                        gpt_answer = extract_answer_from_text(gpt_text)
                        break
                
                if gpt_answer is not None:
                    ground_truth[image_path] = gpt_answer
                    
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    return ground_truth

def load_predictions(jsonl_file):
    """Load predictions from JSONL file."""
    predictions = {}
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                
                # Extract image path
                images = item.get('images', [])
                image_path = None
                
                if images:
                    if isinstance(images[0], dict):
                        image_path = images[0].get('path')
                    else:
                        image_path = images[0]
                
                if not image_path:
                    continue
                    
                # Extract answer from response
                response = item.get('response', '')
                predicted_answer = extract_answer_from_text(response)
                
                if predicted_answer is not None:
                    predictions[image_path] = predicted_answer
                    
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    return predictions

def prepare_bleu_data(ground_truth, predictions):
    """Prepare data for BLEU score calculation."""
    candidates = []
    references_list = []
    
    # Find common image paths
    common_paths = set(ground_truth.keys()) & set(predictions.keys())
    
    print(f"Ground truth items: {len(ground_truth)}")
    print(f"Prediction items: {len(predictions)}")
    print(f"Common items: {len(common_paths)}")
    
    if len(common_paths) == 0:
        print("No common image paths found!")
        return [], []
    
    for path in sorted(common_paths):
        gt_answer = ground_truth[path].strip()
        pred_answer = predictions[path].strip()
        
        # Add to BLEU evaluation lists
        candidates.append(pred_answer)
        references_list.append(gt_answer)
    
    return candidates, references_list

def main():
    import sys

    # File paths from command line arguments or defaults
    if len(sys.argv) >= 3:
        ground_truth_file = sys.argv[1]
        predictions_file = sys.argv[2]
    else:
        ground_truth_file = 'spectra_test.jsonl'
        predictions_file = 'qwen2-5-vl-3b-answer-only-grpo-v0-combine_test-smiles.jsonl'

    print("Loading ground truth data...")
    ground_truth = load_ground_truth(ground_truth_file)
    
    print("Loading prediction data...")
    predictions = load_predictions(predictions_file)
    
    print("Preparing data for BLEU evaluation...")
    candidates, references_list = prepare_bleu_data(ground_truth, predictions)
    
    if len(candidates) == 0:
        print("No valid comparisons found!")
        return
    
    print(f"Evaluating {len(candidates)} answer pairs...")
    
    # Prepare references in the format required by NLTK (list of lists)
    references = [[ref.split()] for ref in references_list]
    # Prepare candidates as list of word lists
    candidates_tokenized = [cand.split() for cand in candidates]
    
    # Calculate BLEU-1 score (unigram)
    bleu_score = corpus_bleu(references, candidates_tokenized, weights=(1.0,))
    
    print("\n" + "="*50)
    print("BLEU SCORE EVALUATION RESULTS")
    print("="*50)
    print(f"Total comparisons: {len(candidates)}")
    print(f"BLEU Score: {bleu_score:.4f}")
    print("="*50)
    
    # Show some examples
    print(f"\nFirst 5 examples:")
    for i in range(min(5, len(candidates))):
        print(f"  {i+1}. GT: '{references_list[i]}'")
        print(f"     PRED: '{candidates[i]}'")
        print()

if __name__ == "__main__":
    main() 