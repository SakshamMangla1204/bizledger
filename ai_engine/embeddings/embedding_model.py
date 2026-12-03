from langchain_ollama import OllamaEmbedding 

def genrate_embeddings(chunks):
    embedding_model=OllamaEmbedding (
        model= "nomic-embed-text"
    )

    embeddings=embedding_model.embed_documents(
        [chunk.page_content for chunks in chunks ]

    )

    return embeddings
