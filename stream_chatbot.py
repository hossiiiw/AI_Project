import dotenv
import os
from openai import OpenAI
import tiktoken
import time
# from transformers import AutoTokenizer


dotenv.load_dotenv()


class StreamChatbot:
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

        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.iteration = 0


# -----------------bot------------------------------


    def bot(self, user_input):
        self.history_messages.append({"role": "user", "content": user_input})

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.history_messages,
            temperature=0.7,
            max_tokens=500,
            stream=True
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content

                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens = self.total_tokens + chunk.usage.total_tokens
                self.input_tokens = self.input_tokens + chunk.usage.prompt_tokens
                self.output_tokens = self.output_tokens + chunk.usage.completion_tokens

        print()
        self.history_messages.append(
            {"role": "assistant", "content": response_text})

        self.iteration += 1

        # self.trim_message()
        self.summrized_message()


# -----------------------chat--------------------------

    def chat(self):
        encoding = tiktoken.get_encoding("o200k_harmony")

        # encoding = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
        while True:

            user_input = input(
                "Ask your question (type 'q' to exit) : ").strip()
            if user_input == "":
                print("Do not send an empty message")
                continue

            if user_input.lower() == "q":
                print("end")
                break

            if user_input.lower() == "r":
                self.reporter()
                continue

            if self.total_tokens > 10000:
                print("Your token is finished")
                self.reporter()
                break

            user_input_token_count = len(encoding.encode(user_input))
            if user_input_token_count > 150:
                print("Your question is too long please ask short question")
                continue

            self.bot(user_input)


# ---------------reporter------------------


    def reporter(self):
        print("---------------------")
        print(f"input_token : {self.input_tokens}")
        print(f"output_token : {self.output_tokens}")
        print(f"total_token : {self.total_tokens}")
        print(
            f"ريال:{((self.input_tokens * 0.05 + self.output_tokens * 0.07) / 1_000_000) * 3_050_000}")
        print("---------------------")

        for m in self.history_messages:
            print(m)


# -------------Trim-------------------------------


    def trim_message(self, max_lenght=4):
        if len(self.history_messages) < max_lenght:
            return

        system_message = [
            m for m in self.history_messages if m["role"] == "system"]

        other_message = [
            m for m in self.history_messages if m["role"] != "system"]

        trimed_messages = other_message[-max_lenght:]

        self.history_messages = [*system_message, *trimed_messages]
# -------------Trim-------------------------------


# --------------summrized message-----------------

    def summrized_message(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [
            m for m in self.history_messages if m["role"] == "system"]
        other_messages = [
            m for m in self.history_messages if m["role"] != "system"]

        if len(other_messages) < 6:
            return

        early_messages, last_messages = (
            other_messages[0:6], other_messages[6:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            temperature=0.4,
            messages=[
                {"role": "system", "content": "summrized these messages concisely and keep key facts and information"},
                *early_messages]
        )

        summrized_messages = {
            "role": "system",
            "content": f"Summary of previous conversations: : {response.choices[0].message.content}"
        }

        self.history_messages = [*system_messages,
                                 summrized_messages, *last_messages]

        print("summarization was successfully")


def main():
    chatbot = StreamChatbot()
    chatbot.chat()


if __name__ == "__main__":
    main()
