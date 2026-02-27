from transformers import pipeline

detector = pipeline(
    "text-classification",
    model="openai-community/roberta-base-openai-detector"
)

result = detector("Your assignment text here")
print(result)
