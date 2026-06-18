#!/usr/bin/env python3
"""实验一：Softmax数值稳定性 —— 对应论文 §6.2，表1"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiments import experiment_1_softmax_stability
experiment_1_softmax_stability()
