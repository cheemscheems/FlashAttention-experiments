#!/usr/bin/env python3
"""实验二：Online Softmax与Full Attention等价性 —— 对应论文 §6.3，表2"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiments import experiment_2_equivalence
experiment_2_equivalence()
