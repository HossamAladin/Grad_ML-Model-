from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

model_path = "."   # or your HuggingFace repo id

tokenizer = AutoTokenizer.from_pretrained(model_path)
model     = AutoModelForTokenClassification.from_pretrained(model_path)

ner = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple",
)

queries = [
    "I want a 7-day trip to Paris for 2 people with a budget of $2000 in July",
    "Plan a romantic getaway to Bali for a week under 3000 dollars",
    "Book a solo backpacking adventure through Southeast Asia for a month",
]

for q in queries:
    print(f"Query: {q}")
    entities = ner(q)
    for e in entities:
        print(f"  {e['entity_group']:<15} {e['word']!r}")
    print()
