import sys
import os
import psycopg2
import json
from src.gaokaollm.model.embedding_model import CustomEmbeddings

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
        WHERE year = %s AND province_id = %s AND min_score >= %s;
        """
        self.cur.execute(query, (year, province, score))
        results = self.cur.fetchall()

        # 按相似度排序
        results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[20]), reverse=True)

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
                "id": result[0],
                "year": result[1],
                "province_id": result[2],
                "university_code": result[3],
                "university_name": result[4],
                "major_name": result[5],
                "min_score": result[6],
                "min_rank": result[7],
                "subject_requirements": result[8],
                "admission_batch": result[9],
                "subjection": result[10],
                "level": result[11],
                "university_type": result[12],
                "nature": result[13],
                "double_first_class": result[14],
                "college985": result[15],
                "college211": result[16],
                "city_name": result[17],
                "website": result[18],
                "admission_province_id": result[19]
            }
            formatted_results.append(formatted_result)
        return formatted_results

    def close(self):
        self.cur.close()
        self.conn.close()
