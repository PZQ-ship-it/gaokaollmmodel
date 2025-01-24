import os
from typing import Any, Optional

import faiss
import pickle

import numpy as np
from langchain_community.docstore import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core import documents
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.utils.Logger import Logger
from src.gaokaollm.utils.tools import check_dir_and_make_if_not_exists
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseBase, VectorDatabaseConfig

logger = Logger()


class ImmutableFaiss(VectorDatabaseBase):
    """
    不可变Faiss向量数据库类，该类在初始化的时候会将所有的document转为向量存储到数据库中，之后无法再进行改动
    简而言之不可变数据库类是用于只读的，一旦加载完数据后续无法更改（插入、删除）
    """

    def __init__(
            self,
            database_config: VectorDatabaseConfig,
            text_information_list: list[Document],
            load_local: bool = False
    ):
        super().__init__(database_config, text_information_list, load_local)
        self.database: Optional[FAISS] = None
        self.ensemble_retriever = None

        self.__init_database()
        self.__init_retriever()

    def __init_database(self) -> None:

        if self.load_local:
            """
                如果load_local这个参数为True则会先加载配置好的路径下的数据，如果加载失败则才会将传入的text_information_list数据放到database中
                数据保存路径参考core/constants.py文件中的VECTOR_DATABASE_DATA_STORE_PATH常量
            """
            self.do_load_local_data()

        # 如果本地数据未加载成功或者不加载本地数据
        if self.database is None:
            logger.info(f"创建不可变向量数据库{self.database_config.database_name}")
            index = faiss.IndexFlatL2(self.database_config.vector_size)
            self.database = FAISS(
                embedding_function=CustomEmbeddings(),
                index=index,
                docstore=InMemoryDocstore(),
                index_to_docstore_id={}
            )

            self.database.add_documents(self.text_information_list)
            self.save_data()

    # k: 每个query检索的个数
    def __init_retriever(self):
        # # 在app加载的时候初始化检索器
        faiss_retriever = self.__init_vector_retriever(self.database_config.k)
        # bm25_retriever = self.__init_keyword_retriever(self.database_config.k)
        # self.ensemble_retriever = EnsembleRetriever(
        #     retrievers=[bm25_retriever, faiss_retriever],
        #     weights=[0.5, 0.5]
        # )
        self.ensemble_retriever = faiss_retriever

    # 向量检索
    def __init_vector_retriever(self, k):
        faiss_retriever = self.database.as_retriever(search_kwargs={"k": k})
        return faiss_retriever

    # 关键词检索
    def __init_keyword_retriever(self, k):
        documents = []
        with open(os.path.join(self.data_dir_path, "index.pkl"), "rb") as f:
            docstore, index_to_docstore_id = pickle.load(f)
        for i in range(len(index_to_docstore_id)):
            _id = index_to_docstore_id[i]
            doc = docstore.search(_id)
            documents.append(doc)
        bm25_retriever = BM25Retriever.from_documents(documents, k=k)
        return bm25_retriever

    # 混合检索
    def search(self, query: str) -> (str, str):
        results = self.ensemble_retriever.invoke(query)
        content = [r.page_content for r in results]
        metadata = [r.metadata for r in results]
        return content, metadata

    def insert_documents(self, documents: list[Document]):
        # 因为是不可变的项链数据库所以这里不提供插入文档数据支持
        logger.warning("使用的数据库类不支持插入")

    def save_data(self) -> None:
        if self.database is None:
            return
        check_dir_and_make_if_not_exists(self.data_dir_path)
        self.database.save_local(self.data_dir_path)

    def do_load_local_data(self) -> None:
        if os.path.exists(self.data_dir_path):
            logger.info(f"检测到\"{self.data_dir_path}\"路径存在数据文件，准备加载数据")
            self.database = FAISS.load_local(
                self.data_dir_path,
                CustomEmbeddings(),
                allow_dangerous_deserialization=True
            )
        else:
            raise FileNotFoundError(f"\"{self.data_dir_path}\"路径不存在")


class MutableFaiss(VectorDatabaseBase):
    """
    可变Faiss向量数据库类，可以在类初始化的时候插入document转为向量存储到数据库中
    支持之后随意插入和删除文档数据，并和本地持久化存储的数据同步
    """

    def __init__(
            self,
            database_config: VectorDatabaseConfig,
            text_information_list: list[Document],
            load_local: bool = False
    ):
        super().__init__(database_config, text_information_list, load_local)
        self.database: Optional[faiss] = None
        self.vectors: np.ndarray = np.empty((0, self.database_config.vector_size))
        self.embedding = CustomEmbeddings()

        self.__init_database()

    def __init_database(self) -> None:

        if self.load_local:
            self.do_load_local_data()

        # 如果本地数据未加载成功或者不加载本地数据
        if self.database is None:
            logger.info(f"创建可变向量数据库{self.database_config.database_name}")
            self.database = faiss.IndexFlatL2(self.database_config.vector_size)
            self.vectors = np.append(self.vectors, self.__embedding_documents(self.text_information_list), axis=0)
            self.database.add(self.vectors)
            self.save_data()

    def __embedding_documents(self, documents: list[Document]) -> np.ndarray:
        content = [document.page_content for document in documents]
        if content:
            vectors = np.array(self.embedding.embed_documents(content), dtype='float32')
        else:
            vectors = np.empty((0, self.database_config.vector_size))
        return vectors

    def insert_documents(self, documents: list[Document]) -> None:
        insert_vectors = self.__embedding_documents(documents)
        self.vectors = np.append(self.vectors, insert_vectors, axis=0)
        self.database.add(insert_vectors)
        self.text_information_list += documents

    def search(self, query: str) -> list[str]:
        vector = np.array([self.embedding.embed_query(query)], dtype='float32')
        D, index = self.database.search(vector, self.database_config.k)
        index = index[0]
        index = [i for i in index if i != -1]
        res = []
        for i in index:
            # 如果索引异常捕获异常，避免循环中断
            try:
                res.append(self.text_information_list[i].page_content)
            except Exception as e:
                pass
        return res

    def __save_to_pkl(self, vectors, text_information_list, way: str) -> None:
        if way == "w":
            with open(os.path.join(self.data_dir_path, 'vectors.pkl'), "wb") as f:
                pickle.dump(vectors, f)
            with open(os.path.join(self.data_dir_path, 'documents.pkl'), "wb") as f:
                pickle.dump(text_information_list, f)
        elif way == "a":
            with open(os.path.join(self.data_dir_path, 'vectors.pkl'), "ab") as f:
                logger.debug(f"v:{vectors}")
                pickle.dump(vectors, f)
            with open(os.path.join(self.data_dir_path, 'documents.pkl'), "ab") as f:
                logger.debug(f"d:{text_information_list}")
                pickle.dump(text_information_list, f)
        else:
            raise ValueError(f"way值必须是\"a\"或者\"w\", 得到的是{way}")

    def save_data(self) -> None:
        if self.database is None:
            return
        check_dir_and_make_if_not_exists(self.data_dir_path)
        self.__save_to_pkl(self.vectors, self.text_information_list, "w")

    def do_load_local_data(self) -> None:
        if os.path.exists(self.data_dir_path):
            logger.info(f"检测到\"{self.data_dir_path}\"路径存在数据文件，准备加载数据")
            with open(os.path.join(self.data_dir_path, 'vectors.pkl'), "rb") as f:
                vectors = pickle.load(f)
                self.vectors = np.empty((0, self.database_config.vector_size))
                self.vectors = np.append(self.vectors, vectors, axis=0)
            with open(os.path.join(self.data_dir_path, 'documents.pkl'), "rb") as f:
                text_information_list = pickle.load(f)
                self.text_information_list.clear()
                self.text_information_list += text_information_list
            self.database = faiss.IndexFlatL2(self.database_config.vector_size)
            self.database.add(self.vectors)
        else:
            raise FileNotFoundError(f"\"{self.data_dir_path}\"路径不存在")
