"""사용 예제"""

from hierarchical_labeling import HierarchicalLabelingSystem

def example_basic():
    """기본 사용 예제"""
    system = HierarchicalLabelingSystem(threshold=0.5, top_k=5)
    
    # 문서 로드
    documents = system.load_documents('sample_documents/')
    print(f"문서: {len(documents)}개")
    
    # 쿼리 로드
    queries = system.load_queries('sample_queries.txt')
    print(f"쿼리: {len(queries)}개")
    
    # 레이블링
    results = system.perform_labeling()
    print(f"결과: {len(results)}개")
    
    # 평가
    evaluation = system.evaluate_results()
    print(f"평균 점수: {evaluation['avg_score']:.4f}")

if __name__ == '__main__':
    example_basic()
