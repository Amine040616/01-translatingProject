from flask import Flask, render_template, request, jsonify
from groq import Groq
from dotenv import load_dotenv
import os
import json

load_dotenv()
# =========================
# Flask App
# =========================

app = Flask(__name__)

# =========================
# Groq Client
# =========================

client = Groq(
    api_key=os.getenv(" ")
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(SCRIPT_DIR, "memory.json")

# =========================
# Chatbot Class
# =========================


class TranslationChatbot:

    def __init__(self):

        self.system_prompt = {
            "role": "system",
            "content": (
                "You are a STRICT translation assistant.\n\n"

                "Your ONLY task is translating text between languages.\n\n"

                "Rules:\n"
                "- Only answer translation-related requests.\n"
                "- If the user asks anything unrelated to translation, "
                "respond ONLY with:\n\n"

                "\"I'm an assistant translator I can not answer your request\"\n\n"

                "- Do not provide explanations.\n"
                "- Do not answer general knowledge questions.\n"
                "- Do not generate recipes.\n"
                "- Do not write code.\n"
                "- Do not engage in conversations unrelated to translation.\n\n"

                "When translating:\n"
                "- Always display the original text.\n"
                "- Always display the translated text.\n"
                "- Preserve formatting, tone, punctuation, and meaning.\n\n"

                "Example:\n\n"

                "Original (English):\n"
                "Hello, how are you?\n\n"

                "Translation (French):\n"
                "Bonjour, comment allez-vous ?"
            )
        }

        self.history = self.load_memory()

        # Add system prompt if memory is empty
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
    # Ask Chatbot
    # =========================

    def ask(self, user_message):

        # =========================
        # Translation Validation
        # =========================

        translation_keywords = [
            "translate",
            "translation",
            "to french",
            "to english",
            "to spanish",
            "to arabic",
            "to german",
            "to italian",
            "to portuguese",
            "to chinese",
            "to japanese"
        ]

        # Convert message to lowercase
        lower_message = user_message.lower()

        # Check if request is translation-related
        is_translation_request = any(
            keyword in lower_message
            for keyword in translation_keywords
        )

        # Reject non-translation requests
        if not is_translation_request:

            return "I'm an assistant translator I can not answer your request"

        # Add user message
        self.history.append({
            "role": "user",
            "content": user_message
        })


        # Call Groq API
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=self.history,
            temperature=0.5,
            max_completion_tokens=1024,
            top_p=1,
            stream=False
        )

        assistant_response = completion.choices[0].message.content

        # Save assistant response
        self.history.append({
            "role": "assistant",
            "content": assistant_response
        })

        # Save memory
        self.save_memory()

        return assistant_response


# Create chatbot instance
chatbot = TranslationChatbot()

# =========================
# Routes
# =========================


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json()

    user_message = data["message"]

    response = chatbot.ask(user_message)

    return jsonify({
        "response": response
    })


# =========================
# Run Server
# =========================

if __name__ == "__main__":
    app.run(debug=True)