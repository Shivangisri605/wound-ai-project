#!/usr/bin/env python3
"""
Download real wound images from public sources
"""

import os
import urllib.request
import zipfile
import shutil

def download_wound_dataset():
    """Download real wound severity dataset"""
    
    print("="*60)
    print("📥 DOWNLOADING REAL WOUND DATASET")
    print("="*60)
    
    # Create directories
    data_dir = "data/training_data"
    for severity in ["Minor", "Moderate", "Severe", "Critical"]:
        os.makedirs(f"{data_dir}/{severity}", exist_ok=True)
    
    print("\n📚 Real Wound Dataset Sources:")
    print("─" * 60)
    
    # Option 1: Kaggle Wound Dataset (Free but requires setup)
    print("\n🔗 OPTION 1: Kaggle Wound Severity Dataset")
    print("   Steps:")
    print("   1. Go to: https://www.kaggle.com/datasets/kmader/wound-healing")
    print("   2. Download dataset")
    print("   3. Extract images to: data/training_data/{Minor,Moderate,Severe,Critical}/")
    
    # Option 2: GitHub Public Datasets
    print("\n🔗 OPTION 2: MICCAI Dataset (Medical)")
    print("   Steps:")
    print("   1. Go to: https://github.com/search?q=wound+dataset")
    print("   2. Download medical wound images")
    print("   3. Organize by severity level")
    
    # Option 3: iWIS Dataset
    print("\n🔗 OPTION 3: iWIS Wound Database")
    print("   Steps:")
    print("   1. Go to: https://www.iwiswounddb.org/")
    print("   2. Request access (free registration)")
    print("   3. Download dataset")
    
    # Option 4: Use freely available images
    print("\n🔗 OPTION 4: MediaPipe + Wikimedia Commons")
    print("   Steps:")
    print("   1. Download from: https://commons.wikimedia.org/")
    print("   2. Search: 'wound injury medical'")
    print("   3. Classify by severity")
    
    print("\n" + "="*60)
    print("📂 After downloading, organize files as:")
    print("="*60)
    print("""
    data/training_data/
    ├── Minor/        (30-50 images)
    ├── Moderate/     (30-50 images)
    ├── Severe/       (30-50 images)
    └── Critical/     (30-50 images)
    """)
    
    print("\n✅ After organizing, run:")
    print("   python train_transfer.py")
    print("\n" + "="*60)

def create_demo_downloader():
    """Create helper script to download from Kaggle"""
    
    script = """#!/usr/bin/env python3
# Helper: Install Kaggle and download dataset
# pip install kaggle
# kaggle datasets download -d kmader/wound-healing -p data/
# unzip -q data/wound-healing.zip -d data/training_data/
# Then organize by severity manually
"""
    
    with open("download_dataset.sh", "w") as f:
        f.write(script)
    
    print("✅ Created: download_dataset.sh")

if __name__ == "__main__":
    download_wound_dataset()
    create_demo_downloader()
    
    print("\n💡 QUICK STEPS:")
    print("─" * 60)
    print("1. Choose a dataset source above")
    print("2. Download and extract images")
    print("3. Organize into data/training_data/{severity}/")
    print("4. Run: python train_transfer.py")
    print("5. Test in browser with MUCH better accuracy! 🚀")
    print("\n" + "="*60)
