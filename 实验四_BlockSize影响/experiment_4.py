#!/usr/bin/env python3
"""实验四：Block Size影响 —— 对应论文 §6.7，表4"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_experiments import experiment_4_block_size
experiment_4_block_size()
