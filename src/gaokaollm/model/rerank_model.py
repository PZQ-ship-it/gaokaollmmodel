import torch
from BCEmbedding import RerankerModel
from src.gaokaollm.agent.config.settings import BCE_V1_PATH

class CustomReranker:
    model = RerankerModel(
        model_name_or_path=BCE_V1_PATH,
        use_fp16=True,
    )

    def compute_score(self, sentence_pairs: list[list[str]]) -> list[float]:
        scores = self.model.compute_score(sentence_pairs)
        return scores

    def rerank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        rerank_results = self.model.rerank(query, passages)
        return rerank_results

if __name__ == '__main__':
    reranker = CustomReranker()
    query = "What is the capital of France?"
    passages = ["Paris is the capital of France.", "Berlin is the capital of Germany."]
    
    # Method 0: Calculate scores of sentence pairs
    sentence_pairs = [[query, passage] for passage in passages]
    scores = reranker.compute_score(sentence_pairs)
    print("Scores:", scores)
    
    # Method 1: Rerank passages
    rerank_results = reranker.rerank(query, passages)
    print("Rerank Results:", rerank_results)