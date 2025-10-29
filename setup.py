from setuptools import setup, find_packages
from pathlib import Path

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

setup(
    name='hierarchical-labeling',
    version='1.0.0',
    author='Hierarchical Labeling Research Team',
    description='Query-Based Hierarchical Labeling System for Big Data Search Enhancement',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/hierarchical-labeling',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.7',
    install_requires=['numpy>=1.19.0'],
    keywords='nlp labeling hierarchical search bigdata',
)
