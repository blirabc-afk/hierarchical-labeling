"""
QFDPM (Query File Data Processing Module)
쿼리 파일 데이터 처리 모듈
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Union, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class QueryData:
    """쿼리 데이터 클래스"""
    
    def __init__(self, text: str, query_id: str = "", 
                 keywords: List[str] = None, query_type: str = "general"):
        self.text = text
        self.id = query_id or f"query_{hash(text) % 10000}"
        self.keywords = keywords or []
        self.type = query_type
        self.vector = None
        
    def to_dict(self):
        return {
            'id': self.id,
            'text': self.text,
            'keywords': self.keywords,
            'type': self.type,
            'vector': self.vector.tolist() if self.vector is not None else None
        }


class SimpleEmbedder:
    """간단한 TF-IDF 기반 임베더"""
    
    def __init__(self, vector_dim: int = 768):
        self.vector_dim = vector_dim
        self.vocabulary = {}
        self.idf = {}
        
    def fit(self, texts):
        doc_count = len(texts)
        word_doc_count = {}
        
        for text in texts:
            words = set(self._tokenize(text))
            for word in words:
                word_doc_count[word] = word_doc_count.get(word, 0) + 1
        
        sorted_words = sorted(word_doc_count.items(), key=lambda x: x[1], reverse=True)[:self.vector_dim]
        
        for idx, (word, count) in enumerate(sorted_words):
            self.vocabulary[word] = idx
            self.idf[word] = np.log(doc_count / (count + 1))
    
    def embed(self, text):
        vector = np.zeros(self.vector_dim)
        words = self._tokenize(text)
        
        word_count = {}
        for word in words:
            word_count[word] = word_count.get(word, 0) + 1
        
        for word, count in word_count.items():
            if word in self.vocabulary:
                idx = self.vocabulary[word]
                tf = count / len(words) if words else 0
                idf = self.idf.get(word, 0)
                vector[idx] = tf * idf
        
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector
    
    def _tokenize(self, text):
        text = re.sub(r'[^\w\s]', ' ', text)
        words = text.split()
        return [w.lower() for w in words if len(w) > 1]


class QFDPMProcessor:
    """쿼리 파일 데이터 처리 프로세서"""
    
    def __init__(self, embedding_dim: int = 768):
        self.embedder = SimpleEmbedder(vector_dim=embedding_dim)
        self.queries = []
        
    def process_file(self, file_path):
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
        
        if file_path.suffix.lower() == '.json':
            queries = self._process_json(file_path)
        elif file_path.suffix.lower() == '.txt':
            queries = self._process_text(file_path)
        else:
            raise ValueError(f"지원하지 않는 파일 형식: {file_path.suffix}")
        
        if queries:
            self.embedder.fit([q.text for q in queries])
        
        processed_queries = []
        for query in queries:
            processed = self.process_query(query.text)
            processed_queries.append(processed)
        
        self.queries.extend(processed_queries)
        return processed_queries
    
    def process_query(self, text):
        keywords = self._extract_keywords(text)
        query_type = self._classify_query(text)
        
        query_data = QueryData(text=text, keywords=keywords, query_type=query_type)
        query_data.vector = self.embedder.embed(text)
        
        return query_data
    
    def _process_json(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        queries = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    queries.append(QueryData(text=item))
                elif isinstance(item, dict):
                    text = item.get('text', item.get('query', ''))
                    if text:
                        queries.append(QueryData(text=text))
        elif isinstance(data, dict):
            if 'queries' in data:
                for q in data['queries']:
                    if isinstance(q, str):
                        queries.append(QueryData(text=q))
        
        return queries
    
    def _process_text(self, file_path):
        queries = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    queries.append(QueryData(text=line))
        return queries
    
    def _extract_keywords(self, text):
        words = re.findall(r'[\w]+', text)
        stopwords = {'은', '는', '이', '가', '을', '를', '의', '에', '에서', '로', '으로', '과', '와'}
        keywords = [w for w in words if w not in stopwords and len(w) > 1]
        return keywords[:10]
    
    def _classify_query(self, text):
        if any(keyword in text for keyword in ['무엇', '정의', '의미', '개념', '뜻']):
            return 'definition'
        if any(keyword in text for keyword in ['방법', '절차', '어떻게', '과정', '단계']):
            return 'procedure'
        if any(keyword in text for keyword in ['요건', '조건', '기준', '자격', '요구사항']):
            return 'condition'
        if any(keyword in text for keyword in ['효과', '결과', '처벌', '제재', '영향']):
            return 'consequence'
        return 'general'
