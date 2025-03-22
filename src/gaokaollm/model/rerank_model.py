import torch
from BCEmbedding import RerankerModel
from src.gaokaollm.agent.config.settings import BCE_V1_PATH
from src.gaokaollm.utils.timer import time_this, time_block, global_timer  # 添加计时工具

class CustomReranker:
    model = RerankerModel(
        model_name_or_path=BCE_V1_PATH,
        use_fp16=True,
    )

    def compute_score(self, sentence_pairs: list[list[str]]) -> list[float]:
        scores = self.model.compute_score(sentence_pairs)
        return scores
    
    @time_this("rerank")
    def rerank(self, query: str, passages: list[str], top_k: int = 10) -> list[tuple[str, float]]:
        rerank_results = self.model.rerank(query, passages)
        # 假设 rerank_results 是一个字典，包含 'rerank_passages' 和 'rerank_scores' 两个键
        rerank_passages = rerank_results['rerank_passages']
        rerank_scores = rerank_results['rerank_scores']
        # 将 rerank_passages 和 rerank_scores 组合成一个列表，并只返回前 top_k 个结果
        combined_results = list(zip(rerank_passages, rerank_scores))
        return combined_results[:top_k]

if __name__ == '__main__':
    reranker = CustomReranker()
    query = "What is the capital of France?"
    passages = ["Paris is the capital of France.", "Berlin is the capital of Germany."]
    
    # Method 0: Calculate scores of sentence pairs
    sentence_pairs = [[query, passage] for passage in passages]
    scores = reranker.compute_score(sentence_pairs)
    print("Scores:", scores)
    
    # Method 1: Rerank passages
    rerank_results = reranker.rerank(query, passages, top_k=1)
    print("Rerank Results:", rerank_results)