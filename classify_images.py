#!/usr/bin/env python3
"""
Helper script to manually classify and move wound images by severity
"""

import os
import shutil
from PIL import Image
import cv2

def show_classification_menu():
    """Interactive image classification and moving"""
    
    print("\n" + "="*70)
    print("🏥 WOUND IMAGE CLASSIFIER - Move images to severity folders")
    print("="*70)
    
    source_dir = "data/data_wound_seg/train_images"
    target_dir = "data/training_data"
    
    # Create severity folders
    severity_folders = ["Minor", "Moderate", "Severe", "Critical"]
    for folder in severity_folders:
        os.makedirs(f"{target_dir}/{folder}", exist_ok=True)
    
    if not os.path.exists(source_dir):
        print(f"❌ Source directory not found: {source_dir}")
        return
    
    images = sorted([f for f in os.listdir(source_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"\n📸 Found {len(images)} images to classify")
    
    # Show instructions
    print("\n" + "─"*70)
    print("📋 INSTRUCTIONS:")
    print("─"*70)
    print("1. Images will be shown with their filenames")
    print("2. Choose severity level (1=Minor, 2=Moderate, 3=Severe, 4=Critical)")
    print("3. Image will be moved to appropriate folder")
    print("4. Press 'q' to quit anytime\n")
    
    # Classification
    classified = 0
    skipped = 0
    
    for idx, img_file in enumerate(images[:10]):  # Show first 10 as demo
        img_path = os.path.join(source_dir, img_file)
        
        print(f"\n[{idx+1}/{len(images[:10])}] Image: {img_file}")
        print("─"*70)
        
        # Show options
        print("\nChoose severity level:")
        print("  1 = Minor     (Small wounds, minor cuts)")
        print("  2 = Moderate  (Medium wounds, moderate tissue damage)")
        print("  3 = Severe    (Large wounds, significant damage)")
        print("  4 = Critical  (Very severe, life-threatening)")
        print("  q = Quit\n")
        
        choice = input("Enter choice (1-4 or q): ").strip().lower()
        
        if choice == 'q':
            print("\n👋 Exiting classification...")
            break
        
        if choice in ['1', '2', '3', '4']:
            severity_idx = int(choice) - 1
            severity = severity_folders[severity_idx]
            target_path = os.path.join(target_dir, severity, img_file)
            
            try:
                shutil.move(img_path, target_path)
                print(f"✅ Moved to: {severity}/")
                classified += 1
            except Exception as e:
                print(f"❌ Error moving file: {e}")
        else:
            print("⚠️  Invalid choice, skipping...")
            skipped += 1
    
    # Summary
    print("\n" + "="*70)
    print(f"✅ Classified: {classified} images")
    print(f"⏭️  Skipped: {skipped} images")
    print("="*70)
    
    # Show current distribution
    print("\n📊 Current Distribution:")
    for severity in severity_folders:
        count = len([f for f in os.listdir(f"{target_dir}/{severity}") 
                    if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"   {severity}: {count} images")
    
    print("\n💡 Next step: Run 'python train_real.py' to train with classified data!")

def bulk_move_script():
    """Script to move all images in bulk"""
    
    print("\n" + "="*70)
    print("📁 BULK MOVE INSTRUCTIONS")
    print("="*70)
    
    print("""
MANUAL FOLDER OPERATIONS:

1. Open Windows File Explorer
2. Go to: data/data_wound_seg/train_images
3. View all images
4. Create 4 new folders in data/training_data/:
   - Minor
   - Moderate
   - Severe
   - Critical

5. Manually classify images and move them:
   - Right-click image → Cut
   - Go to appropriate severity folder
   - Paste image

COMMAND LINE METHOD:
-------------------
You can also move files using PowerShell:

# Example: Move first 500 images to Minor
ls data/data_wound_seg/train_images/*.jpg | select -first 500 | move-item -destination data/training_data/Minor/

# Example: Move next 500 to Moderate
ls data/data_wound_seg/train_images/*.jpg | select -skip 500 -first 500 | move-item -destination data/training_data/Moderate/

PYTHON METHOD:
--------------
Run this Python script to classify manually:
python classify_images.py
""")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'bulk':
        bulk_move_script()
    else:
        show_classification_menu()
