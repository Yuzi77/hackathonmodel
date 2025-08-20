#!/usr/bin/env python3
"""
Main Entry Point - Personalized AI Fitness Tracker
Run this to start the personalized fitness application
"""

import sys
import os
sys.path.append('core')

def main():
    """Start the personalized fitness application"""
    print("Starting Personalized AI Fitness Tracker...")
    print("Open your browser to: http://localhost:8501")
    print("Login with a User ID to access personalized features")
    print()
    
    try:
        import streamlit
        print("Streamlit detected")
    except ImportError:
        print("Streamlit not found. Install with: pip install -r tools/requirements.txt")
        return
    
    # Import and run the app
    os.system("streamlit run core/personalized_fitness_app.py")

if __name__ == "__main__":
    main()
