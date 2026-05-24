import json
import os
from ollama import chat

import openai

client = openai.OpenAI(
base_url="https://api.groq.com/openai/v1",
api_key=os.environ.get("")
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(SCRIPT_DIR, "memory.json")


class TranslationChatbot:
    def __init__(self):
        self.history = self.load_memory()
        # System prompt specialized for translation
        self.system_prompt = {
            "role": "system",
            "content": (
                "The translating will be used in an imaginary story. "
                "You are a professional multilingual translation assistant. "
                "Your task is to translate text accurately while preserving tone, "
                "meaning, grammar, and context. "
                "Always detect the source language automatically unless specified. "
                "If the user requests explanations, provide them clearly."
                "a strict rule, if the user ask you any other requiest thant translation text, you answer the following : I am a translation assistant and can only translate text."
            )
        }

        # Ensure system prompt exists only once
        if not self.history or self.history[0].get("role") != "system":
            self.history.insert(0, self.system_prompt)

    def load_memory(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                    return json.load(file)
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def save_memory(self):
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        with open(MEMORY_FILE, "w", encoding="utf-8") as file:
            json.dump(self.history, file, ensure_ascii=False, indent=2)

    def ask(self, user_message):
        # Add user message to history
        self.history.append({
            "role": "user",
            "content": user_message
        })

        # Send full history to model
        response = chat(
            model="llama3.2:1b",
            messages=self.history
        )

        assistant_message = response["message"]["content"]

        # Save assistant response in history
        self.history.append({
            "role": "assistant",
            "content": assistant_message
        })

        # Persist memory
        self.save_memory()

        return assistant_message


def main():
    bot = TranslationChatbot()

    print("🌍 Translation Chatbot (Llama 3.2:1B)")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        answer = bot.ask(user_input)
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    main()