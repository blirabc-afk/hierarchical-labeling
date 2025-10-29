"""
Hierarchical Labeling System
빅데이터 검색 성능 향상을 위한 쿼리 기반 계층적 레이블링 라이브러리
"""

__version__ = '1.0.0'
__author__ = 'Hierarchical Labeling Research Team'

from .sfdpm import SFDPMProcessor, DocumentNode, DocumentTree
from .qfdpm import QFDPMProcessor, QueryData
from .bdlpm import BDLPMProcessor, HierarchicalBDLPM, FlatBDLPM, LabelPair
from .system import HierarchicalLabelingSystem, quick_label

__all__ = [
    'SFDPMProcessor', 'DocumentNode', 'DocumentTree',
    'QFDPMProcessor', 'QueryData',
    'BDLPMProcessor', 'HierarchicalBDLPM', 'FlatBDLPM', 'LabelPair',
    'HierarchicalLabelingSystem', 'quick_label',
]

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
