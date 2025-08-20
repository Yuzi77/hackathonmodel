#!/usr/bin/env python3
"""
Training Entry Point - Train AI with Your Data
Run this to train the AI with your own dataset
"""

import sys
import os
sys.path.append('core')

if __name__ == "__main__":
    from core.train_with_own_data import train_with_your_data
    train_with_your_data()
