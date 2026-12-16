from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest(query, sentence):
    embedding_query = model.encode(query)
    embedding = model.encode(sentence)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embedding):
        similarity = util.cos_sim(vector, embedding_query).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentence[closest_index]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = input("enter your query : ")

    test = find_closest(query, sentences)
    print(test)


if __name__ == "__main__":
    main()
