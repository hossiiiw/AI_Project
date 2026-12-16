from sentence_transformers import SentenceTransformer, util


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    user_input = input("enter your query : ")

    embedding = model.encode(sentences)
    query_emedding = model.encode(user_input)

    similarity = util.semantic_search(query_emedding, embedding, top_k=1)
    index = similarity[0][0]["corpus_id"]
    score = similarity[0][0]["score"]

    print(f"'{sentences[index]}' is closest with {score} score")


if __name__ == "__main__":
    main()
