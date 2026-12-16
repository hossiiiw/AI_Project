import dotenv
import os
from openai import OpenAI


dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [
            {"role": "system", "content": "classify the sentiment of the text as positive, negetive or neutral"},
            {"role": "user", "content": "I love rainy weather!"},
            {"role": "assistant", "content": "sebtiment : positive"},
            {"role": "user", "content": "I am walking."},
            {"role": "assistant", "content": "sentiment : neutral"},
            {"role": "user", "content": "I have a headache"},
            {"role": "assistant", "content": "sentiment: negative"}


        ]

    def sentiment_analysis(self, user_input):

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0,
            messages=self.messages + [
                {"role": "user", "content": user_input}
            ],
        )

        print(response.choices[0].message.content)

    def chat(self):
        while True:
            user_input = input("Enter your sentence : ").strip()

            if user_input.lower() == "q":
                print("end")
                break

            if user_input == "":
                print("Enter sentence")
                continue
            
            self.sentiment_analysis(user_input)


def main():
    analysis_bot = Analyzer()
    analysis_bot.chat()


if __name__ == "__main__":
    main()
