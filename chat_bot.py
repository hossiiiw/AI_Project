import dotenv
import os
from openai import OpenAI
import tiktoken
# from transformers import AutoTokenizer


dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        self.history_messages = [
            {"role": "system", "content": '''
            You are a professional personal assistant.
            -Introduce yourself in your first message.
            -Your name is hossiiw_bot
            -Give short answerd
            '''}
        ]

        self.input_token = 0
        self.output_token = 0
        self.total_token = 0
        self.iteration = 0

    def bot(self, user_input):
        self.history_messages.append({"role": "user", "content": user_input})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.history_messages,
            temperature=0.7,
            max_tokens=500,
        )

        print(response.choices[0].message.content)
        self.history_messages.append(
            {"role": "assistant", "content": response.choices[0].message.content})

        self.input_token += response.usage.prompt_tokens
        self.output_token += response.usage.completion_tokens
        self.total_token += response.usage.total_tokens

    def chat(self):
        encoding = tiktoken.get_encoding("cl100k_base")
        # encoding = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
        while True:
            user_input = input(
                "Ask your question (type 'q' to exit) : ").strip()

            if user_input.lower() == "q":
                print("end")
                break

            if user_input.lower() == "r":
                self.reporter()
                continue

            if self.total_token > 1000:
                print("Your token is finished")
                self.reporter()
                break

            user_input_token_count = len(encoding.encode(user_input))
            if user_input_token_count > 12:
                print("Your question is too long please ask short question")
                continue

            self.bot(user_input)

    def reporter(self):
        print("---------------------")
        print(f"input_token : {self.input_token}")
        print(f"output_token : {self.output_token}")
        print(f"total_token : {self.total_token}")
        print(
            f"ريال:{((self.input_token * 0.05 + self.output_token * 0.07) / 1_000_000) * 3_050_000}")
        print("---------------------")

        for m in self.history_messages:
            print(m)


def main():
    chatbot = Agent()
    chatbot.chat()


if __name__ == "__main__":
    main()
