from transformers import pipeline


class SentimentAnalyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

    def sentiment_analysis(self):
        labels = ["positive", "negetive", "neutral"]

        while True:
            user_input = input("enter your sentence : ").strip()

            if user_input.lower() == "q":
                print("end")
                break

            if user_input == "":
                print("Enter sentence please")
                continue

            result = self.classifier(user_input, candidate_labels=labels)

            print(result["labels"])
            print(result["scores"])


def main():
    analyzer = SentimentAnalyzer()
    analyzer.sentiment_analysis()


if __name__ == "__main__":
    main()
