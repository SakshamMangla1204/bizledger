from langchain_ollama import OllamaEmbeddings


def generate_embeddings(chunks):
    embedding_model = OllamaEmbeddings(
        model="nomic-embed-text",
    )

    embeddings = embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    return embeddings
