import logging

DEFAULT_ENCODING = 'utf-8'
LOGGING_LEVEL = logging.DEBUG  # 日志等级设置，目前是debug登记日志会输出所有日志
LOGGING_DIR_PATH = "log"  # 存储日志目录路径
VECTOR_DATABASE_DATA_STORE_PATH = r"/home/ubuntu/code/vectorDatabase_new" # 向量数据库数据存储本地路径
BGE_M3_PATH = r"/home/ubuntu/model/bge-m3"  # bge-m3路径
BCE_V1_PATH = r"/home/ubuntu/model/bce-reranker-base_v1"  # bce-reranker-base_v1路径
MYSQL_HOST = "120.55.65.148"
MYSQL_PORT = 9306
MYSQL_USER = "root"
MYSQL_PASSWORD = "gaokaollmmodel2024!"
MYSQL_DB = "gaokao_llm"
OLLAMA_API_URL = "http://localhost:11434"
TRACKING_FILE_PATH = "track_data"

POSTGRES_HOST = "localhost"
POSTGRES_USER = "postgres"
POSTGRES_PASSWORD = "AIIA2024!"
POSTGRES_DB = "gaokaodb"

REDIS_HOST = 'localhost'
REDIS_PORT = 6379
REDIS_PASSWORD = 'gaokaollmmodel2024redis!'

SCHOOL_FILE_PATH = r"/home/ubuntu/code/pzq/gaokaollmmodel/preload_data/school.txt"
MAJOR_FILE_PATH = r"/home/ubuntu/code/pzq/gaokaollmmodel/preload_data/major.txt"

OPENAI_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
OPENAI_API_KEY = "sk-c34e453855ab40119d73c61839451f15"
MODEL_NAME = "qwen-turbo"