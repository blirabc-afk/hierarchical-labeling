# Hierarchical Labeling System

빅데이터 검색 성능 향상을 위한 쿼리 기반 계층적 레이블링 시스템

## 설치

```bash
pip install -e .
```

## 빠른 시작

```python
from hierarchical_labeling import HierarchicalLabelingSystem

# 시스템 초기화
system = HierarchicalLabelingSystem()

# 문서 로드
documents = system.load_documents('path/to/documents')

# 쿼리 로드
queries = system.load_queries(['계약 해지 조건은?', '손해배상 절차는?'])

# 레이블링
results = system.perform_labeling()

# 평가
evaluation = system.evaluate_results()
print(f"평균 점수: {evaluation['avg_score']:.4f}")
```

## 기능

- 계층 구조 보존 (장-절-조-항-호-목)
- 양방향 레이블링
- 의미 기반 매핑
- 성능 비교 (계층 vs 평면)

## 라이센스

MIT License
