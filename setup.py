from setuptools import setup, find_packages

setup(
    name="cnnClassifier",
    version="0.0.0",
    author="Arpita",
    packages=find_packages(where="src"),
    package_dir={"": "src"}
)