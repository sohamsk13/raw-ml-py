import pdfplumber
import pandas as pd
import re

file_path = "2024_CAP1.pdf" # <--- MAKE SURE THIS MATCHES YOUR FILENAME

# Regex patterns
college_pattern = re.compile(r"^(\d{4,6})\s-\s(.+)$")
branch_pattern = re.compile(r"^(\d{9,10})\s-\s(.+)$")

results = []

# OPTIMIZATION: Settings to make table finding faster and more accurate
# We tell it to look for explicit grid lines, not whitespace
TABLE_SETTINGS = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
}

print(f"Opening {file_path}...")

with pdfplumber.open(file_path) as pdf:
    total_pages = len(pdf.pages)
    print(f"Total pages found: {total_pages}")

    for i, page in enumerate(pdf.pages):
        # Progress indicator so you know it's not frozen
        print(f"Processing page {i + 1}/{total_pages}...", end="\r")
        
        # 1. Extract text lines for headers
        text_lines = page.extract_text_lines()
        
        # 2. Extract tables using optimized settings
        # This will now skip the heavy "guessing" algorithms
        tables = page.find_tables(table_settings=TABLE_SETTINGS)
        
        for table in tables:
            table_top_y = table.bbox[1]
            
            # Find headers (College/Branch)
            current_college_code = "Unknown"
            current_college_name = "Unknown"
            current_branch_code = "Unknown"
            current_branch_name = "Unknown"
            
            relevant_lines = [line for line in text_lines if line['bottom'] < table_top_y]
            
            for line in reversed(relevant_lines):
                text = line['text'].strip()
                branch_match = branch_pattern.match(text)
                if branch_match and current_branch_name == "Unknown":
                    current_branch_code = branch_match.group(1)
                    current_branch_name = branch_match.group(2)
                
                college_match = college_pattern.match(text)
                if college_match and current_college_name == "Unknown":
                    current_college_code = college_match.group(1)
                    current_college_name = college_match.group(2)
                
                if current_branch_name != "Unknown" and current_college_name != "Unknown":
                    break

            # 3. Extract data
            data = table.extract()
            if not data: continue

            headers = data[0]
            for row in data[1:]:
                for idx, cell_value in enumerate(row):
                    if cell_value and idx < len(headers):
                        category = headers[idx]
                        if not category: continue # Skip empty header columns
                        
                        clean_val = str(cell_value).replace('\n', ' ')
                        match = re.search(r"(\d+)\s*\(([\d\.]+)\)", clean_val)
                        
                        if match:
                            results.append({
                                "College_Code": current_college_code,
                                "College_Name": current_college_name,
                                "Branch_Code": current_branch_code,
                                "Branch_Name": current_branch_name,
                                "Category": category,
                                "Rank": match.group(1),
                                "Score_Percentile": match.group(2)
                            })

print("\nSaving to CSV...")
df = pd.DataFrame(results)
df.to_csv("MHT_CET_Cutoffs_Optimized.csv", index=False)
print("Done! Check 'MHT_CET_Cutoffs_Optimized.csv'")
