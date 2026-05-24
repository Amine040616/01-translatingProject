import json
import os
from groq import Groq

# =========================
# Configuration
# =========================

client = Groq(
    api_key=" "
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(SCRIPT_DIR, "memory.json")
# =========================
# Translation Chatbot
# =========================


class TranslationChatbot:

    def __init__(self):

        self.system_prompt = {
            "role": "system",
            "content": (
                "You are a professional multilingual translation assistant. "
                "Translate text accurately while preserving meaning, tone, "
                "grammar, and context. "
                "Detect the source language automatically unless specified. "
                "Keep answers concise unless explanations are requested."
            )
        }

        self.history = self.load_memory()

        # Ensure system prompt exists
        if len(self.history) == 0:
            self.history.append(self.system_prompt)

    # =========================
    # Load Memory
    # =========================

    def load_memory(self):

        if os.path.exists(MEMORY_FILE):

            with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)

        return []

    # =========================
    # Save Memory
    # =========================

    def save_memory(self):

        with open(MEMORY_FILE, "w", encoding="utf-8") as file:
            json.dump(
                self.history,
                file,
                ensure_ascii=False,
                indent=2
            )

    # =========================
    # Chat Method
    # =========================

    def ask(self, user_message):

        # Add user message to history
        self.history.append({
            "role": "user",
            "content": user_message
        })

        # Optional context limit
        MAX_MESSAGES = 30

        if len(self.history) > MAX_MESSAGES:
            self.history = (
                [self.system_prompt] +
                self.history[-MAX_MESSAGES:]
            )

        print("\nBot: ", end="", flush=True)

        assistant_response = ""

        # Streaming response from Groq
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=self.history,
            temperature=0.3,
            max_completion_tokens=1024,
            top_p=1,
            stream=True
        )

        for chunk in completion:

            content = chunk.choices[0].delta.content or ""

            assistant_response += content

            print(content, end="", flush=True)

        print("\n")

        # Save assistant response
        self.history.append({
            "role": "assistant",
            "content": assistant_response
        })

        # Persist memory
        self.save_memory()

        return assistant_response

    # =========================
    # Clear Memory
    # =========================

    def clear_memory(self):

        self.history = [self.system_prompt]

        self.save_memory()

        print("Memory cleared.")


# =========================
# Main Application
# =========================

def main():

    chatbot = TranslationChatbot()

    print("=" * 50)
    print("🌍 Translation Chatbot with Groq + Llama")
    print("Type 'exit' to quit")
    print("Type 'clear' to reset memory")
    print("=" * 50)

    while True:

        user_input = input("\nYou: ")

        # Exit
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # Clear memory
        if user_input.lower() == "clear":
            chatbot.clear_memory()
            continue

        # Ask chatbot
        chatbot.ask(user_input)


# =========================
# Run
# =========================

if __name__ == "__main__":
    main()