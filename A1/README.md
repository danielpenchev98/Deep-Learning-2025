# Deep Learning Assigment 1

## Description
The purpose of this document is for the reviewers of the assigment to be able to setup their environment in order to run the three notebooks

## Getting Started

### Dependencies

* Python (version 3.11.9)
* Numpy (version 1.26.4)
* Scikit-Learn (version 1.5.2)
* Matplotlib - (version 3.9.1)
* Pytorch - (version >=2.3)
* Pip/Conda dependency manager

Note: the versions in the brackets are just the versions of the dependency with which the notebook was ran.

### Installing

#### Installing with Pip

```bash
pip install numpy==1.26.4
pip install scikit-learn==1.5.2
pip install matplotlib.pyplot==3.9.1
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```
#### Installing with Conda

```bash
conda install numpy=1.26.4
conda install scikit-learn=1.5.2
conda install matplotlib.pyplot=3.9.1
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

### Executing program

The code for each task starts with a comment of this type:
```bash
# Task X
```
The code included in the cells before the next cell with the comment type "# Task Y" is assumed to be part of task X. The same cell that contains the name of the task also includes all the dependencies needed for the code, dedicated to that task, to be executed.
Hence, it is highly advisable the cells to be executed sequentially.