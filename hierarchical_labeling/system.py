"""
Hierarchical Labeling System - 통합 시스템
"""

from typing import List, Dict, Union, Optional
from pathlib import Path
import json
import logging

from .sfdpm import SFDPMProcessor, DocumentTree
from .qfdpm import QFDPMProcessor, QueryData
from .bdlpm import BDLPMProcessor, HierarchicalBDLPM, FlatBDLPM, LabelPair

logger = logging.getLogger(__name__)


class HierarchicalLabelingSystem:
    """계층적 레이블링 시스템 통합 인터페이스"""
    
    def __init__(self, threshold: float = 0.5, top_k: int = 10, use_hierarchy: bool = True):
        self.sfdpm = SFDPMProcessor()
        self.qfdpm = QFDPMProcessor()
        
        if use_hierarchy:
            self.bdlpm = HierarchicalBDLPM(threshold=threshold, top_k=top_k)
        else:
            self.bdlpm = FlatBDLPM(threshold=threshold, top_k=top_k)
        
        self.documents = []
        self.queries = []
        self.results = []
        
    def load_documents(self, file_paths):
        if isinstance(file_paths, (str, Path)):
            path = Path(file_paths)
            if path.is_dir():
                file_paths = list(path.glob('*.json'))
            else:
                file_paths = [path]
        
        logger.info(f"문서 로드 시작: {len(file_paths)}개 파일")
        self.documents = self.sfdpm.batch_process(file_paths)
        logger.info(f"문서 로드 완료: {len(self.documents)}개")
        
        return self.documents
    
    def load_queries(self, file_path):
        if isinstance(file_path, list):
            self.queries = [self.qfdpm.process_query(q) for q in file_path]
        else:
            self.queries = self.qfdpm.process_file(file_path)
        
        logger.info(f"쿼리 로드 완료: {len(self.queries)}개")
        return self.queries
    
    def perform_labeling(self, documents=None, queries=None):
        documents = documents or self.documents
        queries = queries or self.queries
        
        if not documents:
            raise ValueError("문서가 로드되지 않았습니다.")
        if not queries:
            raise ValueError("쿼리가 로드되지 않았습니다.")
        
        logger.info(f"레이블링 시작: {len(documents)}개 문서 x {len(queries)}개 쿼리")
        
        all_results = []
        for doc in documents:
            pairs = self.bdlpm.batch_process(doc, queries)
            all_results.extend(pairs)
        
        self.results = all_results
        logger.info(f"레이블링 완료: {len(all_results)}개 쌍 생성")
        
        return all_results
    
    def evaluate_results(self, results=None):
        results = results or self.results
        evaluation = self.bdlpm.evaluate_pairs(results)
        logger.info(f"평가 완료: 평균 점수 {evaluation['avg_score']:.4f}")
        return evaluation
    
    def compare_methods(self, documents=None, queries=None):
        documents = documents or self.documents
        queries = queries or self.queries
        
        # 계층 구조
        hierarchical_bdlpm = HierarchicalBDLPM(
            threshold=self.bdlpm.threshold,
            top_k=self.bdlpm.top_k
        )
        
        hierarchical_results = []
        for doc in documents:
            pairs = hierarchical_bdlpm.batch_process(doc, queries)
            hierarchical_results.extend(pairs)
        
        h_eval = hierarchical_bdlpm.evaluate_pairs(hierarchical_results)
        
        # 평면 구조
        flat_bdlpm = FlatBDLPM(
            threshold=self.bdlpm.threshold,
            top_k=self.bdlpm.top_k
        )
        
        flat_results = []
        for doc in documents:
            pairs = flat_bdlpm.batch_process(doc, queries)
            flat_results.extend(pairs)
        
        f_eval = flat_bdlpm.evaluate_pairs(flat_results)
        
        comparison = {
            'hierarchical': h_eval,
            'flat': f_eval,
            'improvement': {
                'avg_score_diff': h_eval['avg_score'] - f_eval['avg_score'],
                'percentage': (
                    (h_eval['avg_score'] - f_eval['avg_score']) / f_eval['avg_score'] * 100
                    if f_eval['avg_score'] > 0 else 0
                )
            }
        }
        
        logger.info(f"비교 완료: 계층 구조가 {comparison['improvement']['percentage']:.2f}% 향상")
        return comparison
    
    def save_results(self, output_path, results=None):
        results = results or self.results
        
        output_data = {
            'total_pairs': len(results),
            'label_pairs': [pair.to_dict() for pair in results]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"결과 저장 완료: {output_path}")
    
    def get_statistics(self):
        return {
            'documents': len(self.documents),
            'queries': len(self.queries),
            'results': len(self.results),
            'evaluation': self.evaluate_results() if self.results else None
        }


def quick_label(document_path, query_path, output_path=None, 
                threshold=0.5, top_k=10):
    system = HierarchicalLabelingSystem(threshold=threshold, top_k=top_k)
    system.load_documents(document_path)
    system.load_queries(query_path)
    results = system.perform_labeling()
    
    if output_path:
        system.save_results(output_path)
    
    return results
