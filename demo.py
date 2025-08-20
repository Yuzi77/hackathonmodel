#!/usr/bin/env python3
"""
Demo Entry Point - See 14-Day Learning Simulation
Run this to see how the AI learns over time
"""

import sys
import os
sys.path.append('core')
sys.path.append('demos')

if __name__ == "__main__":
    from demos.demo_personalized_learning import simulate_user_journey, compare_base_vs_personalized, demonstrate_continuous_learning
    
    print("PERSONALIZED FITNESS AI DEMONSTRATION")
    print("This demo shows how the AI learns from user data and adapts recommendations")
    print()
    
    # Demo 1: User journey
    simulate_user_journey("demo_user_1", days=14)
    
    # Demo 2: Base vs Personalized comparison
    compare_base_vs_personalized()
    
    # Demo 3: Continuous learning
    demonstrate_continuous_learning()
    
    print()
    print("DEMO COMPLETE!")
    print("Run 'python main.py' to start the personalized fitness app!")
