"""
Setup script for Post-ACDF Infection Detection Model package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / 'README.md'
long_description = readme_file.read_text() if readme_file.exists() else ''

# Read requirements
requirements_file = Path(__file__).parent / 'requirements.txt'
requirements = []
if requirements_file.exists():
    with open(requirements_file) as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='post-acdf-detection',
    version='1.0.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='Deep learning model for post-ACDF infection detection from cervical spine X-rays',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/post-acdf-detection-model',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Healthcare Industry',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Medical Science Apps.',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'pytest-cov>=4.1.0',
            'black>=23.7.0',
            'flake8>=6.1.0',
            'mypy>=1.5.0',
        ],
        'docs': [
            'sphinx>=6.0.0',
            'sphinx-rtd-theme>=1.3.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'acdf-train=train:main',
            'acdf-evaluate=evaluate:main',
            'acdf-predict=predict:main',
            'acdf-validate=scripts.validate_dataset:main',
        ],
    },
    include_package_data=True,
    package_data={
        'post_acdf_detection': [
            'configs/*.yaml',
        ],
    },
    keywords='medical-imaging deep-learning infection-detection cervical-spine acdf computer-vision',
    project_urls={
        'Bug Reports': 'https://github.com/yourusername/post-acdf-detection-model/issues',
        'Source': 'https://github.com/yourusername/post-acdf-detection-model',
        'Documentation': 'https://github.com/yourusername/post-acdf-detection-model/docs',
    },
)
