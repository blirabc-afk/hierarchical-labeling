"""
SFDPM (Structured File Data Processing Module)
구조화된 파일 데이터 처리 모듈
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)


class DocumentNode:
    """문서 계층 구조의 노드"""
    
    def __init__(self, node_id: str, title: str, content: str, 
                 node_type: str = "text", level: int = 0, 
                 number: str = "", path: str = ""):
        self.id = node_id
        self.title = title
        self.content = content
        self.type = node_type
        self.level = level
        self.number = number
        self.path = path
        self.parent = None
        self.children = []
        self.vector = None
        
    def add_child(self, child):
        child.parent = self
        self.children.append(child)
        
    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'type': self.type,
            'level': self.level,
            'number': self.number,
            'path': self.path
        }


class DocumentTree:
    """문서 트리 구조"""
    
    def __init__(self, document_name: str = ""):
        self.document_name = document_name
        self.root = None
        self.nodes = []
        
    def add_node(self, node):
        self.nodes.append(node)
        if self.root is None:
            self.root = node
            
    def get_all_nodes(self):
        return self.nodes
    
    def get_nodes_by_type(self, node_type: str):
        return [node for node in self.nodes if node.type == node_type]
    
    def to_dict(self):
        return {
            'document_name': self.document_name,
            'total_nodes': len(self.nodes),
            'nodes': [node.to_dict() for node in self.nodes]
        }


class SFDPMProcessor:
    """구조화 파일 데이터 처리 프로세서"""
    
    PATTERNS = {
        'chapter': r'제\s*([0-9]+)\s*장',
        'section': r'제\s*([0-9]+)\s*절',
        'article': r'제\s*([0-9]+)\s*조',
        'paragraph': r'[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]',
        'item_num': r'^\s*([0-9]+)\.',
        'item_kor': r'^\s*([가-힣])\.',
        'subitem': r'^\s*([0-9]+)\)',
    }
    
    def __init__(self):
        self.current_chapter = None
        self.current_section = None
        self.current_article = None
        
    def process_file(self, file_path):
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
        
        if file_path.suffix.lower() == '.json':
            return self._process_json(file_path)
        elif file_path.suffix.lower() == '.txt':
            return self._process_text(file_path)
        else:
            raise ValueError(f"지원하지 않는 파일 형식: {file_path.suffix}")
    
    def process_lawgov_json(self, file_path):
        file_path = Path(file_path)
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        law_name = data.get('law_name', file_path.stem)
        tree = DocumentTree(document_name=law_name)
        
        text_content = self._extract_text_from_json(data)
        
        if not text_content:
            logger.warning(f"텍스트를 찾을 수 없습니다: {file_path}")
            return tree
        
        self._parse_hierarchy(text_content, tree)
        
        return tree
    
    def _extract_text_from_json(self, data):
        possible_keys = ['content', 'text', 'body', 'article', 'law_content', '조문', '내용']
        
        for key in possible_keys:
            if key in data:
                content = data[key]
                if isinstance(content, str):
                    return content
                elif isinstance(content, list):
                    return '\n'.join(str(item) for item in content)
        
        return json.dumps(data, ensure_ascii=False)
    
    def _process_json(self, file_path):
        return self.process_lawgov_json(file_path)
    
    def _process_text(self, file_path):
        tree = DocumentTree(document_name=file_path.stem)
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        self._parse_hierarchy(content, tree)
        
        return tree
    
    def _parse_hierarchy(self, content, tree):
        lines = content.split('\n')
        node_counter = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            classification = self._classify_line(line)
            
            if classification:
                node = DocumentNode(
                    node_id=f"node_{node_counter}",
                    title=classification['title'],
                    content=line,
                    node_type=classification['type'],
                    level=classification['level'],
                    number=classification['number'],
                    path=self._build_path(classification)
                )
                
                tree.add_node(node)
                self._update_context(classification, node)
                node_counter += 1
    
    def _classify_line(self, line):
        for key in ['chapter', 'section', 'article']:
            match = re.search(self.PATTERNS[key], line)
            if match:
                number = match.group(1)
                title = line[match.end():].strip()
                level = {'chapter': 0, 'section': 1, 'article': 2}[key]
                return {'type': key, 'level': level, 'number': number, 'title': title}
        
        match = re.search(self.PATTERNS['paragraph'], line)
        if match:
            return {'type': 'paragraph', 'level': 3, 'number': match.group(0), 
                   'title': line[match.end():].strip()}
        
        for key, level in [('item_num', 4), ('item_kor', 4), ('subitem', 5)]:
            match = re.search(self.PATTERNS[key], line)
            if match:
                return {'type': 'item' if level == 4 else 'subitem', 'level': level,
                       'number': match.group(1), 'title': line[match.end():].strip()}
        
        return {'type': 'text', 'level': 6, 'number': '', 'title': line}
    
    def _build_path(self, classification):
        parts = []
        if self.current_chapter:
            parts.append(f"chapter_{self.current_chapter}")
        if self.current_section:
            parts.append(f"section_{self.current_section}")
        if self.current_article:
            parts.append(f"article_{self.current_article}")
        if classification['number']:
            parts.append(f"{classification['type']}_{classification['number']}")
        return '/' + '/'.join(parts) if parts else '/root'
    
    def _update_context(self, classification, node):
        if classification['type'] == 'chapter':
            self.current_chapter = classification['number']
            self.current_section = None
            self.current_article = None
        elif classification['type'] == 'section':
            self.current_section = classification['number']
            self.current_article = None
        elif classification['type'] == 'article':
            self.current_article = classification['number']
    
    def batch_process(self, file_paths):
        trees = []
        for file_path in file_paths:
            try:
                tree = self.process_file(file_path)
                trees.append(tree)
            except Exception as e:
                logger.error(f"파일 처리 실패 {file_path}: {e}")
        return trees
