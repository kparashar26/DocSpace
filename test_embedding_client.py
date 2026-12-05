
from app.services.embedding_service import embedding_service


def main():
    # Check whether the main API can reach the embedding service.
    embedding_service.health_check()
    print("Embedding service health check: PASSED")

    # Test dense and sparse embedding generation through the HTTP client.
    results = embedding_service.embed_documents_with_sparse(
        ["DocSpace uses BGE-M3 for document retrieval."]
    )

    # Read the first embedding result.
    embedding = results[0]

    # Verify the response structure expected by existing services.
    print("Response keys:", embedding.keys())

    # Verify dense vector dimensions.
    print("Dense dimensions:", len(embedding["dense"]))

    # Verify sparse vector structure.
    print("Sparse indices:", len(embedding["sparse"]["indices"]))
    print("Sparse values:", len(embedding["sparse"]["values"]))

    # Test query embedding generation.
    query_embedding = embedding_service.embed_query_with_sparse(
        "How does DocSpace retrieve documents?"
    )

    print("Query dense dimensions:", len(query_embedding["dense"]))
    print("Query sparse indices:", len(query_embedding["sparse"]["indices"]))

    print("\nMAIN API EMBEDDING CLIENT TEST PASSED")

    # Close the HTTP client after testing.
    embedding_service.close()


if __name__ == "__main__":
    main()
