from FlagEmbedding import BGEM3FlagModel
from langchain_core.embeddings import Embeddings
from src.gaokaollm.agent.config.settings import BGE_M3_PATH

class CustomEmbeddings(Embeddings):
    model = BGEM3FlagModel(
        BGE_M3_PATH,
        # use_fp16=True,
    )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.encode(text)

    def encode(self, input):
        output = self.model.encode(
            input,
            batch_size=12,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )
        dense_embeddings = output['dense_vecs']
        dense_embeddings = dense_embeddings.tolist()
        return dense_embeddings

    def decode(self, vectors: list[list[float]]) -> list[str]:
        output = self.model.decode(vectors)
        return output['texts']

if __name__ == '__main__':
    custom_embeddings = CustomEmbeddings()
    res = custom_embeddings.embed_documents(['tt', 'aa'])
    print(res)