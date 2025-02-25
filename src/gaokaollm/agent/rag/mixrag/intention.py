from src.gaokaollm.model.embedding_model import CustomEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import numpy as np

class IntentionManager:
    def __init__(self):
        self.custom_embeddings = CustomEmbeddings()
        # 预定义意图参考向量，可在初始化时计算，也可以后续动态更新
        self.intent_refs = {
            'recommend': self.custom_embeddings.embed_query("志愿填报推荐学校推荐专业"),
            'score_line': self.custom_embeddings.embed_query("分数线查询"),
            'subject_require': self.custom_embeddings.embed_query("选科要求查询"),
            'general': self.custom_embeddings.embed_query("一般高考问题"),
            'other': self.custom_embeddings.embed_query("其他问题")
        }
        # 统一归一化参考向量
        self.intent_refs_norm = {k: normalize([v], norm='l2')[0] for k, v in self.intent_refs.items()}

    def aggregate_intent(self, rewrites: list[str], method: str = 'mean') -> np.ndarray:
        """利用BGE-M3嵌入对输入文本进行意图聚合"""
        embeddings = self.custom_embeddings.embed_documents(rewrites)
        embeddings_norm = normalize(embeddings, axis=1, norm='l2')
        if method == 'mean':
            return np.mean(embeddings_norm, axis=0)
        elif method == 'sc':
            centroid = np.mean(embeddings_norm, axis=0)
            similarities = cosine_similarity([centroid], embeddings_norm)
            return embeddings_norm[np.argmax(similarities)]
        else:
            raise ValueError(f"Unsupported method: {method}")

    def classify_intent(self, vector: np.ndarray) -> str:
        """根据输入向量进行意图分类"""
        query_vector_norm = normalize([vector], norm='l2')[0]
        similarities = {
            intent: cosine_similarity([query_vector_norm], [ref_vec])[0][0]
            for intent, ref_vec in self.intent_refs_norm.items()
        }
        return max(similarities, key=similarities.get)