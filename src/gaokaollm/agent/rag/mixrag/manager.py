import os
import pickle
from typing import Optional

from langchain_core.documents import Document

from src.gaokaollm.agent.config.settings import VECTOR_DATABASE_DATA_STORE_PATH
from src.gaokaollm.utils.Logger import Logger
from src.gaokaollm.utils.tools import check_dir_and_make_if_not_exists
from src.gaokaollm.agent.rag.mixrag.database_faiss import VectorDatabaseConfig, ImmutableFaiss, MutableFaiss
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseBase, VectorDatabaseTypeEnum

logger = Logger()


class VectorDatabaseManager:
    vector_database_mapper: dict[str, VectorDatabaseBase] = {}
    CONFIG_FILE_NAME = "config.pkl"
    has_load_from_local = False  # 是否已经调用过load_local_data方法从本地加载过数据了

    @staticmethod
    def create_target_vector_database(
            database_config: VectorDatabaseConfig,  # 数据配置文件
            text_information_list: list[Document],  # 存储的初始数据
            load_local: bool = False  # 创建数据库之后是否先从本地加载数据
    ) -> VectorDatabaseBase:
        if database_config.vector_database_type == VectorDatabaseTypeEnum.IMMUTABLE_FAISS:
            return ImmutableFaiss(database_config, text_information_list, load_local)
        elif database_config.vector_database_type == VectorDatabaseTypeEnum.MUTABLE_FAISS:
            return MutableFaiss(database_config, text_information_list, load_local)
        else:
            raise NotImplementedError("传入的vector_database_type异常，无法创建对应的向量数据库对象")

    @classmethod
    def vector_database_config_save_to_local(cls, save_path: str, config: VectorDatabaseConfig) -> None:
        check_dir_and_make_if_not_exists(save_path)
        with open(os.path.join(save_path, cls.CONFIG_FILE_NAME), "wb") as f:
            pickle.dump(config, f)

    @classmethod
    def read_vector_database_config_from_local(cls, save_path: str) -> VectorDatabaseConfig:
        with open(os.path.join(save_path, cls.CONFIG_FILE_NAME), "rb") as f:
            loaded_config = pickle.load(f)
        if not isinstance(loaded_config, VectorDatabaseConfig):
            raise TypeError("读取的向量数据库类型异常")
        return loaded_config

    # todo 考虑使用多线程加速加载本地数据
    @classmethod
    def load_local_data(cls) -> None:
        if cls.has_load_from_local:
            return

        dir_list = os.listdir(VECTOR_DATABASE_DATA_STORE_PATH)
        for database_name in dir_list:
            try:
                target_data_save_path = os.path.join(VECTOR_DATABASE_DATA_STORE_PATH, database_name)
                database_config = VectorDatabaseManager.read_vector_database_config_from_local(target_data_save_path)
                database = VectorDatabaseManager.create_target_vector_database(
                    database_config=database_config,
                    text_information_list=[],
                    load_local=True
                )
                cls.vector_database_mapper[database.database_config.database_name] = database
            except Exception as e:
                logger.error("加载本地数据出错")
                logger.error(e)
        cls.has_load_from_local = True

    @classmethod
    def get_database(cls, database_name: str) -> Optional[VectorDatabaseBase]:
        """
        通过数据库名称拿到对应的向量数据库
        :param database_name: 向量数据库名称
        :return: 存在对应的实例返回否则返回None
        """
        return cls.vector_database_mapper.get(database_name)

    @classmethod
    def create_database(
            cls,
            database_config: VectorDatabaseConfig,
            text_information_list: list[Document]
    ) -> None:
        """
        创建对应的向量数据库，如果该数据库存在则不创建
        :param database_config: 向量数据库配置
        :param text_information_list: 保存到向量数据库中的数据，如果为不可变向量数据库，则只能在这块传入文档数据，后续就无法改变
        """
        if cls.get_database(database_config.database_name) is not None:
            return
        database = VectorDatabaseManager.create_target_vector_database(
            database_config=database_config,
            text_information_list=text_information_list
        )
        path = os.path.join(VECTOR_DATABASE_DATA_STORE_PATH, database_config.database_name)
        VectorDatabaseManager.vector_database_config_save_to_local(save_path=path, config=database_config)
        cls.vector_database_mapper[database_config.database_name] = database

    @classmethod
    def get_database_otherwise_create(
            cls,
            database_config: VectorDatabaseConfig,
            text_information_list: list[Document]
    ) -> VectorDatabaseBase:
        """
        通过数据库名称拿到对应的向量数据库，如果不存在该数据库则创建一个并返回创建的数据库
        :param database_config: 创建数据库需要的配置
        :param text_information_list: 文档数据
        :return: 对应数据库实例
        """

        if cls.get_database(database_config.database_name) is None:
            cls.create_database(database_config, text_information_list)
        return cls.get_database(database_config.database_name)

VectorDatabaseManager.load_local_data()
