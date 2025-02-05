import sys
import os
import psycopg2
import json
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.utils.tools import postgres_column_translation 

class DatabaseManager:
    def __init__(self, dbname, user, password, host):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host
        )
        self.cur = self.conn.cursor()
        self.embeddings = CustomEmbeddings()

    def search_with_filters(self, year, province, score, query_text, top_k=10):
        # 将输入文本转换为向量
        query_vector = self.embeddings.embed_query(query_text)

        # 先用关键词过滤一遍
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, city_name, website, admission_province_id, vector_vector
        FROM documents_new
        WHERE year = %s AND admission_province_id = %s AND min_score >= %s;
        """
        self.cur.execute(query, (year, province, score))
        results = self.cur.fetchall()

        # 确保 vector_vector 是浮点数列表
        results = [(result[:-1], json.loads(result[-1])) for result in results]

        # 按相似度排序
        results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[1]), reverse=True)

        # 返回前 top_k 个结果
        return self._format_results(results[:top_k])

    def search(self, query_text, top_k=10):
        # 将输入文本转换为向量
        query_vector = self.embeddings.embed_query(query_text)

        # 使用 pgvector 进行向量相似性搜索
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, city_name, website, admission_province_id, vector_vector
        FROM documents_new
        ORDER BY vector_vector <-> %s::vector
        LIMIT %s;
        """
        self.cur.execute(query, (query_vector, top_k))
        results = self.cur.fetchall()

        # 确保 vector_vector 是浮点数列表
        results = [(result[:-1], json.loads(result[-1])) for result in results]

        return self._format_results(results)

    def _cosine_similarity(self, vec1, vec2):
        dot_product = sum(p*q for p, q in zip(vec1, vec2))
        magnitude = (sum([val**2 for val in vec1]) * sum([val**2 for val in vec2])) ** 0.5
        if not magnitude:
            return 0
        return dot_product / magnitude

    def _format_results(self, results):
        formatted_results = []
        for result in results:
            formatted_result = {
                "year": result[0][1],
                "province_id": result[0][2],
                "university_code": result[0][3],
                "university_name": result[0][4],
                "major_name": result[0][5],
                "min_score": result[0][6],
                "min_rank": result[0][7],
                "subject_requirements": result[0][8],
                "admission_batch": result[0][9],
                "subjection": result[0][10],
                "level": result[0][11],
                "university_type": result[0][12],
                "nature": result[0][13],
                "double_first_class": "是" if result[0][14] else "否",
                "college985": "是" if result[0][15] else "否",
                "college211": "是" if result[0][16] else "否",
                "city_name": result[0][17],
                "website": result[0][18],
                "admission_province_id": result[0][19]
            }
            formatted_results.append(formatted_result)
        return [self._format_result_string(result) for result in formatted_results]

    def _format_result_string(self, result):
        return ', '.join([f"{postgres_column_translation[key]}:{value}" for key, value in result.items()])

    def close(self):
        self.cur.close()
        self.conn.close()