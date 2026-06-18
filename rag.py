import json
import os
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

import numpy as np
from mlx_lm import generate, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
DATASET_PATH = "brian_tracy_persona_dataset.jsonl"
MODEL_ID = ">Your Model<"


def load_dataset(path):
    questions = []
    answers = []
    with open(path, "r") as f:
        for line in f:
            data = json.loads(line)
            messages = data.get("messages", [])
            user_msg = next(
                (m["content"] for m in messages if m["role"] == "user"), None
            )
            assistant_msg = next(
                (m["content"] for m in messages if m["role"] == "assistant"), None
            )
            if user_msg and assistant_msg:
                questions.append(user_msg)
                answers.append(assistant_msg)
    return questions, answers


questions, answers = load_dataset(DATASET_PATH)
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

model, tokenizer = load(MODEL_ID)


def retrieve(query, top_k=1):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, question_vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    return [(questions[i], answers[i], similarities[i]) for i in top_indices]


def main():
    while True:
        try:
            user_input = input("> ").strip()
            if user_input.lower() in ["exit", "quit"]:
                break
            if not user_input:
                continue

            results = retrieve(user_input, top_k=3)
            context = "\n---\n".join([res[1] for res in results])

            # Use chat template logic if the model supports it
            if (
                hasattr(tokenizer, "apply_chat_template")
                and tokenizer.chat_template is not None
            ):
                messages = [
                    {
                        "role": "system",
                        "content": "You are Brian Tracy. Use the provided context to answer the user's question. Stay in character: direct, practical, and inspiring.",
                    },
                    {
                        "role": "user",
                        "content": f"Context: {context}\n\nQuestion: {user_input}",
                    },
                ]
                # Qwen models often use the enable_thinking flag in the apply_chat_template
                try:
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    # If that flag isn't supported by the tokenizer's method, fall back to default
                    prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )

            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=6000,
                verbose=False,
            )
            formatted_response = color_bold(response.strip())
            print(formatted_response)
            print()  # Add a newline for readability between interactions

        except (EOFError, KeyboardInterrupt):
            print("\nStay focused and take action!")
            break
        except Exception as e:
            # Silent error handling for a cleaner UI, only print if absolutely necessary
            continue


def color_bold(text):
    # ANSI escape code for bold: \033[1m and reset: \033[0m
    import re

    return re.sub(r"\*\*(.*?)\*\*", r"\033[1m\1\033[0m", text)


if __name__ == "__main__":
    main()
