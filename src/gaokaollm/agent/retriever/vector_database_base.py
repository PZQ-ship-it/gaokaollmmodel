import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from langchain_core.documents import Document

from src.gaokaollm.agent.config.settings import VECTOR_DATABASE_DATA_STORE_PATH


class VectorDatabaseTypeEnum(Enum):
    IMMUTABLE_FAISS = 0
    MUTABLE_FAISS = 1


@dataclass
class VectorDatabaseConfig:
    database_name: str = "default"  # 数据库名称
    vector_size: int = 1024  # 向量维度
    k: int = 5, # 检索的k值
    vector_database_type: VectorDatabaseTypeEnum = VectorDatabaseTypeEnum.IMMUTABLE_FAISS # 数据库类型

    def __post_init__(self):
        # 检查 vector_size 是否为正整数
        if self.vector_size <= 0:
            raise ValueError(f"vector_size不能为负数, 得到的是:{self.vector_size}")

        # 检查 k 是否是非负整数
        if self.k < 0:
            raise ValueError(f"k must vector_size不能为负数, 得到的是:{self.k}")

        # 可以添加更多的自定义验证逻辑
        if not self.database_name or self.database_name == "" or len(self.database_name) >= 100:
            raise ValueError("非法数据库名称")

        if not isinstance(self.vector_database_type, VectorDatabaseTypeEnum):
            raise ValueError("传入的vector_database_type类型有误")


class VectorDatabaseBase(ABC):
    def __init__(
            self,
            database_config: VectorDatabaseConfig,
            text_information_list: list[Document],
            load_local: bool = False  # 是否要从本地加载数据,如果该值为True，则初始化类的时候会先加载本地路径下的数据
    ):
        self.database_config = database_config
        self.text_information_list = text_information_list
        self.data_dir_path = os.path.join(VECTOR_DATABASE_DATA_STORE_PATH, self.database_config.database_name)
        self.load_local = load_local

    # 插入文本数据函数
    @abstractmethod
    def insert_documents(self, documents: list[Document]) -> None:
        pass

    # 搜索相似度函数
    @abstractmethod
    def search(self, query: str) -> Any:
        pass

    # 保存数据到本地
    @abstractmethod
    def save_data(self):
        pass

    # 读取本地数据
    @abstractmethod
    def do_load_local_data(self) -> None:
        pass
