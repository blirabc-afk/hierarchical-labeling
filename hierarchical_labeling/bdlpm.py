"""
BDLPM (Bidirectional Data Labeling Processing Module)
양방향 데이터 레이블링 처리 모듈
"""

import numpy as np
from typing import List, Dict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class LabelPair:
    """레이블 쌍 클래스"""
    
    def __init__(self, query_text: str, node_id: str, node_title: str,
                 node_path: str, score: float, rank: int = 0):
        self.query_text = query_text
        self.node_id = node_id
        self.node_title = node_title
        self.node_path = node_path
        self.score = score
        self.rank = rank
        self.created_at = datetime.now()
        
    def to_dict(self):
        return {
            'query': self.query_text,
            'node_id': self.node_id,
            'node_title': self.node_title,
            'node_path': self.node_path,
            'score': float(self.score),
            'rank': self.rank,
            'created_at': self.created_at.isoformat()
        }


class BDLPMProcessor:
    """양방향 데이터 레이블링 프로세서"""
    
    def __init__(self, threshold: float = 0.5, top_k: int = 10, alpha: float = 0.5):
        self.threshold = threshold
        self.top_k = top_k
        self.alpha = alpha
        
    def process(self, document_tree, query_data):
        nodes = document_tree.get_all_nodes()
        
        if not nodes or query_data.vector is None:
            return []
        
        for node in nodes:
            if node.vector is None:
                node.vector = self._simple_vectorize(node.content)
        
        similarities = self._calculate_bidirectional_similarity(
            query_data.vector,
            [node.vector for node in nodes]
        )
        
        label_pairs = []
        for i, (node, score) in enumerate(zip(nodes, similarities)):
            if score >= self.threshold:
                pair = LabelPair(
                    query_text=query_data.text,
                    node_id=node.id,
                    node_title=node.title,
                    node_path=node.path,
                    score=score
                )
                label_pairs.append(pair)
        
        label_pairs.sort(key=lambda x: x.score, reverse=True)
        label_pairs = label_pairs[:self.top_k]
        
        for rank, pair in enumerate(label_pairs, 1):
            pair.rank = rank
        
        return label_pairs
    
    def batch_process(self, document_tree, query_data_list):
        all_pairs = []
        for query_data in query_data_list:
            pairs = self.process(document_tree, query_data)
            all_pairs.extend(pairs)
        logger.info(f"배치 레이블링 완료: {len(all_pairs)}개 쌍 생성")
        return all_pairs
    
    def _calculate_bidirectional_similarity(self, query_vector, node_vectors):
        node_vectors_array = np.array(node_vectors)
        
        q_to_d = self._cosine_similarity_batch(
            query_vector.reshape(1, -1),
            node_vectors_array
        ).flatten()
        
        d_to_q = self._cosine_similarity_batch(
            node_vectors_array,
            query_vector.reshape(1, -1)
        ).flatten()
        
        epsilon = 1e-8
        bidirectional_scores = 2 * (q_to_d * d_to_q) / (q_to_d + d_to_q + epsilon)
        
        return bidirectional_scores
    
    def _cosine_similarity_batch(self, X, Y):
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        Y_norm = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
        similarity = np.dot(X_norm, Y_norm.T)
        return similarity
    
    def _simple_vectorize(self, text, dim=768):
        np.random.seed(hash(text) % (2**32))
        vector = np.random.randn(dim)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector
    
    def evaluate_pairs(self, label_pairs):
        if not label_pairs:
            return {
                'total_pairs': 0,
                'avg_score': 0.0,
                'max_score': 0.0,
                'min_score': 0.0
            }
        
        scores = [pair.score for pair in label_pairs]
        
        return {
            'total_pairs': len(label_pairs),
            'avg_score': float(np.mean(scores)),
            'max_score': float(np.max(scores)),
            'min_score': float(np.min(scores)),
            'std_score': float(np.std(scores))
        }


class HierarchicalBDLPM(BDLPMProcessor):
    """계층 정보를 활용하는 BDLPM"""
    
    def __init__(self, threshold=0.5, top_k=10, alpha=0.5, hierarchy_weight=0.2):
        super().__init__(threshold, top_k, alpha)
        self.hierarchy_weight = hierarchy_weight


class FlatBDLPM(BDLPMProcessor):
    """평면 구조 BDLPM (비교용)"""
    
    def _calculate_bidirectional_similarity(self, query_vector, node_vectors):
        node_vectors_array = np.array(node_vectors)
        similarities = self._cosine_similarity_batch(
            query_vector.reshape(1, -1),
            node_vectors_array
        ).flatten()
        return similarities
