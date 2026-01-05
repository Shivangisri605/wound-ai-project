import json
import os
from datetime import datetime
from typing import List, Dict
import pandas as pd

class WoundTracker:
    """Track wound analysis history"""
    
    def __init__(self, data_file: str = "data/wound_records.json"):
        self.data_file = data_file
        self.records = []
        self.load_records()
    
    def load_records(self):
        """Load records from file"""
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r') as f:
                    self.records = json.load(f)
            else:
                self.records = []
        except Exception as e:
            print(f"Error loading records: {e}")
            self.records = []
    
    def save_records(self):
        """Save records to file"""
        try:
            os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
            with open(self.data_file, 'w') as f:
                json.dump(self.records, f, indent=4, default=str)
        except Exception as e:
            print(f"Error saving records: {e}")
    
    def add_record(self, record: Dict):
        """Add a new wound analysis record"""
        self.records.append(record)
        self.save_records()
    
    def get_records(self) -> pd.DataFrame:
        """Get all records as DataFrame"""
        if not self.records:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.records)
        return df
    
    def clear_records(self):
        """Clear all records"""
        self.records = []
        self.save_records()
    
    def get_statistics(self) -> Dict:
        """Get statistics from records"""
        if not self.records:
            return {}
        
        df = self.get_records()
        
        stats = {
            'total_analyses': len(df),
            'severity_distribution': df['severity'].value_counts().to_dict() if 'severity' in df else {},
            'average_confidence': df['confidence'].mean() if 'confidence' in df else 0
        }
        
        return stats
    
    def export_records(self, filename: str = None) -> str:
        """Export records to CSV"""
        if filename is None:
            filename = f"wound_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        df = self.get_records()
        filepath = os.path.join('data', filename)
        os.makedirs('data', exist_ok=True)
        
        df.to_csv(filepath, index=False)
        return filepath
