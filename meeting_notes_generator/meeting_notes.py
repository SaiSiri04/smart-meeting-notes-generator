from transformers import pipeline
import nltk

# Download necessary resources for NLP
nltk.download('punkt')

# Load summarization pipeline
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_meeting(transcript):
    summary = summarizer(transcript, max_length=130, min_length=30, do_sample=False)
    return summary[0]['summary_text']

def extract_action_items(transcript):
    sentences = nltk.sent_tokenize(transcript)
    action_items = [s for s in sentences if any(word in s.lower() for word in ["should", "need to", "plan to", "will"])]
    return action_items

if __name__ == "__main__":
    print("\n=== Smart Meeting Notes Generator ===\n")
    transcript = input("Paste your meeting transcript:\n\n")
    
    print("\n--- Summary ---")
    print(summarize_meeting(transcript))
    
    print("\n--- Action Items ---")
    actions = extract_action_items(transcript)
    if actions:
        for i, action in enumerate(actions, 1):
            print(f"{i}. {action}")
    else:
        print("No clear action items found.")
