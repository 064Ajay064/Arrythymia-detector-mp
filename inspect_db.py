import json
import os

def check_db():
    try:
        with open('reports_db.json', 'r') as f:
            data = json.load(f)
        
        records = [r for r in data.get('records', []) if r.get('record_id') == '102']
        
        print(f"Found {len(records)} reports for Record 102")
        
        for i, r in enumerate(records):
            beats = r.get('total_beats', 0)
            gen_time = r.get('generated_at', 'Unknown')
            # Calculate duration if start/end times exist, otherwise estimate
            # MIT-BIH 102 is approx 2187 beats usually.
            print(f"Report {i+1}: Beats={beats}, Generated={gen_time}")
            
    except Exception as e:
        print(f"Error reading DB: {e}")

if __name__ == "__main__":
    check_db()
