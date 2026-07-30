import csv
import json
import math
import os
from collections import Counter, defaultdict

# Paths
INPUT_CSV = r'd:/Downloads 1/Portfolio/2000.csv'
CLEANED_CSV = r'd:/Downloads 1/Portfolio/2000_preprocessed_cleaned.csv'
CONSOLIDATED_CSV = r'd:/Downloads 1/Portfolio/2000_ticker_consolidated.csv'
SUMMARY_JSON = r'd:/Downloads 1/Portfolio/2000_summary_statistics.json'
DASHBOARD_HTML = r'd:/Downloads 1/Portfolio/portfolio_dashboard.html'

def run_preprocessing():
    print("--- STARTING PORTFOLIO PREPROCESSING PIPELINE ---")
    
    # Step 1: Read and validate raw data
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")
        
    with open(INPUT_CSV, mode='r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader)
        raw_rows = list(reader)
        
    print(f"[1/5] Loaded {len(raw_rows)} raw records from {INPUT_CSV}")
    
    # Step 2: Data Cleaning & Type Conversion
    cleaned_records = []
    null_count = 0
    raw_weight_sum = 0.0
    
    for i, row in enumerate(raw_rows):
        if len(row) < 3:
            null_count += 1
            continue
        comp = row[0].strip()
        weight_str = row[1].strip()
        ticker = row[2].strip().upper()
        
        if not comp or not weight_str or not ticker:
            null_count += 1
            continue
            
        try:
            w_float = float(weight_str)
        except ValueError:
            print(f"Error parsing weight on line {i+2}: '{weight_str}'")
            null_count += 1
            continue
            
        raw_weight_sum += w_float
        cleaned_records.append({
            'Company': comp,
            'Raw_Weight': w_float,
            'Ticker': ticker
        })

    # Step 3: Sorting by Weight Descending to establish exact Rank
    cleaned_records.sort(key=lambda x: x['Raw_Weight'], reverse=True)
    
    weights = [r['Raw_Weight'] for r in cleaned_records]
    n = len(weights)
    
    # Calculate IQR for outlier detection
    # Exact quartile positions
    def get_percentile(data_sorted_asc, p):
        k = (len(data_sorted_asc) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return data_sorted_asc[int(k)]
        d0 = data_sorted_asc[int(f)] * (c - k)
        d1 = data_sorted_asc[int(c)] * (k - f)
        return d0 + d1

    weights_asc = sorted(weights)
    q1 = get_percentile(weights_asc, 0.25)
    median_val = get_percentile(weights_asc, 0.50)
    q3 = get_percentile(weights_asc, 0.75)
    iqr = q3 - q1
    outlier_threshold = q3 + 1.5 * iqr
    
    # Mean and Std Dev
    mean_val = sum(weights) / n
    variance = sum((x - mean_val)**2 for x in weights) / n
    std_dev = math.sqrt(variance)
    
    # Skewness
    skewness = (sum((x - mean_val)**3 for x in weights) / n) / (std_dev**3) if std_dev > 0 else 0
    
    # Step 4: Feature Engineering
    cum_weight = 0.0
    enriched_rows = []
    
    for rank_idx, record in enumerate(cleaned_records, start=1):
        raw_w = record['Raw_Weight']
        norm_w = (raw_w / raw_weight_sum) * 100.0  # Normalize to exactly 100%
        cum_weight += norm_w
        
        # Tier classification
        if rank_idx <= 10:
            tier = 'Mega-Cap (Top 10)'
        elif rank_idx <= 50:
            tier = 'Large-Cap (Top 11-50)'
        elif rank_idx <= 200:
            tier = 'Mid-Cap (Top 51-200)'
        else:
            tier = 'Small-Cap (Rest)'
            
        # Status classification
        ticker = record['Ticker']
        if ticker == 'DELISTED':
            status = 'Delisted'
        elif ticker == 'PRIVATE':
            status = 'Private'
        else:
            status = 'Active'
            
        is_outlier = raw_w > outlier_threshold
        
        enriched_rows.append({
            'Rank': rank_idx,
            'Company': record['Company'],
            'Ticker': record['Ticker'],
            'Raw_Weight': round(raw_w, 4),
            'Normalized_Weight': round(norm_w, 6),
            'Weight_Fraction': round(norm_w / 100.0, 6),
            'Cumulative_Weight': round(cum_weight, 6),
            'Market_Cap_Tier': tier,
            'Status': status,
            'Is_Outlier': is_outlier
        })
        
    print(f"[2/5] Feature engineering completed for {len(enriched_rows)} holdings.")

    # Step 5: Ticker Level Consolidation
    ticker_map = defaultdict(lambda: {
        'Company_Count': 0,
        'Raw_Weight_Sum': 0.0,
        'Normalized_Weight_Sum': 0.0,
        'Companies': [],
        'Status': ''
    })
    
    for row in enriched_rows:
        t = row['Ticker']
        ticker_map[t]['Company_Count'] += 1
        ticker_map[t]['Raw_Weight_Sum'] += row['Raw_Weight']
        ticker_map[t]['Normalized_Weight_Sum'] += row['Normalized_Weight']
        ticker_map[t]['Companies'].append(f"{row['Company']} ({row['Normalized_Weight']:.3f}%)")
        ticker_map[t]['Status'] = row['Status']
        
    consolidated_rows = []
    for t, data in ticker_map.items():
        consolidated_rows.append({
            'Ticker': t,
            'Company_Count': data['Company_Count'],
            'Total_Raw_Weight': round(data['Raw_Weight_Sum'], 4),
            'Total_Normalized_Weight': round(data['Normalized_Weight_Sum'], 6),
            'Status': data['Status'],
            'Companies': "; ".join(data['Companies'])
        })
        
    consolidated_rows.sort(key=lambda x: x['Total_Normalized_Weight'], reverse=True)
    
    for rank_idx, r in enumerate(consolidated_rows, start=1):
        r['Consolidated_Rank'] = rank_idx

    # Step 6: Concentration Metrics & HHI
    top5_w = sum(r['Normalized_Weight'] for r in enriched_rows[:5])
    top10_w = sum(r['Normalized_Weight'] for r in enriched_rows[:10])
    top20_w = sum(r['Normalized_Weight'] for r in enriched_rows[:20])
    top50_w = sum(r['Normalized_Weight'] for r in enriched_rows[:50])
    
    hhi = sum((r['Normalized_Weight'] / 100.0) ** 2 for r in enriched_rows)
    eff_n = 1.0 / hhi if hhi > 0 else 0
    
    # Status Breakdown
    active_rows = [r for r in enriched_rows if r['Status'] == 'Active']
    delisted_rows = [r for r in enriched_rows if r['Status'] == 'Delisted']
    private_rows = [r for r in enriched_rows if r['Status'] == 'Private']
    
    # Multi-company Tickers
    multi_tickers = [r for r in consolidated_rows if r['Company_Count'] > 1 and r['Ticker'] not in ('DELISTED', 'PRIVATE')]

    summary_stats = {
        "dataset_metadata": {
            "source_file": "2000.csv",
            "total_records": n,
            "null_values_count": null_count,
            "raw_weight_sum": round(raw_weight_sum, 6),
            "normalized_weight_sum": round(sum(r['Normalized_Weight'] for r in enriched_rows), 6)
        },
        "statistical_summary": {
            "mean_weight_pct": round(mean_val, 6),
            "std_dev_pct": round(std_dev, 6),
            "min_weight_pct": round(min(weights), 6),
            "q1_weight_pct": round(q1, 6),
            "median_weight_pct": round(median_val, 6),
            "q3_weight_pct": round(q3, 6),
            "max_weight_pct": round(max(weights), 6),
            "iqr_pct": round(iqr, 6),
            "skewness": round(skewness, 6),
            "outlier_threshold_pct": round(outlier_threshold, 6),
            "outlier_count": sum(1 for r in enriched_rows if r['Is_Outlier'])
        },
        "portfolio_concentration": {
            "top_5_weight_pct": round(top5_w, 4),
            "top_10_weight_pct": round(top10_w, 4),
            "top_20_weight_pct": round(top20_w, 4),
            "top_50_weight_pct": round(top50_w, 4),
            "herfindahl_index_hhi": round(hhi, 6),
            "effective_number_of_stocks": round(eff_n, 2)
        },
        "status_breakdown": {
            "active": {
                "count": len(active_rows),
                "weight_pct": round(sum(r['Normalized_Weight'] for r in active_rows), 4)
            },
            "delisted": {
                "count": len(delisted_rows),
                "weight_pct": round(sum(r['Normalized_Weight'] for r in delisted_rows), 4)
            },
            "private": {
                "count": len(private_rows),
                "weight_pct": round(sum(r['Normalized_Weight'] for r in private_rows), 4)
            }
        },
        "mergers_and_acquisitions": {
            "multi_company_ticker_count": len(multi_tickers),
            "tickers": [
                {
                    "ticker": t['Ticker'],
                    "company_count": t['Company_Count'],
                    "consolidated_weight_pct": t['Total_Normalized_Weight'],
                    "companies": t['Companies']
                } for t in multi_tickers
            ]
        }
    }

    # Step 7: Export CSV Files & JSON
    # Write Cleaned Row-by-Row CSV
    fieldnames_clean = ['Rank', 'Company', 'Ticker', 'Raw_Weight', 'Normalized_Weight', 
                         'Weight_Fraction', 'Cumulative_Weight', 'Market_Cap_Tier', 'Status', 'Is_Outlier']
    with open(CLEANED_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_clean)
        writer.writeheader()
        writer.writerows(enriched_rows)
    print(f"[3/5] Cleaned CSV written to {CLEANED_CSV}")

    # Write Consolidated Ticker CSV
    fieldnames_cons = ['Consolidated_Rank', 'Ticker', 'Company_Count', 'Total_Raw_Weight', 
                       'Total_Normalized_Weight', 'Status', 'Companies']
    with open(CONSOLIDATED_CSV, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_cons)
        writer.writeheader()
        writer.writerows(consolidated_rows)
    print(f"[4/5] Consolidated Ticker CSV written to {CONSOLIDATED_CSV}")

    # Write Summary Statistics JSON
    with open(SUMMARY_JSON, mode='w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=2)
    print(f"[5/5] Summary statistics JSON written to {SUMMARY_JSON}")

    # Step 8: Strict Mathematical Assertions & Verification
    print("\n--- RUNNING STRICT MATHEMATICAL ASSERTIONS ---")
    
    # Assertion 1: Zero null values
    assert null_count == 0, f"Assertion Failed: null_count is {null_count}, expected 0"
    print("[OK] Assertion Passed: Zero null or missing values.")

    # Assertion 2: Total record count
    assert len(enriched_rows) == 499, f"Assertion Failed: Record count is {len(enriched_rows)}, expected 499"
    print("[OK] Assertion Passed: Exactly 499 records processed.")

    # Assertion 3: Exact 100.0000% normalized weight sum
    tot_norm = sum(r['Normalized_Weight'] for r in enriched_rows)
    assert abs(tot_norm - 100.0) < 1e-4, f"Assertion Failed: Normalized weight sum is {tot_norm:.6f}, expected 100.0"
    print(f"[OK] Assertion Passed: Exact normalized weight sum = {tot_norm:.6f}%.")

    # Assertion 4: Proper Rank ordering
    for i in range(len(enriched_rows) - 1):
        curr_r = enriched_rows[i]
        next_r = enriched_rows[i+1]
        assert curr_r['Rank'] < next_r['Rank'], f"Rank order failed at index {i}"
        assert curr_r['Raw_Weight'] >= next_r['Raw_Weight'], f"Weight order failed at rank {curr_r['Rank']} vs {next_r['Rank']}"
    print("[OK] Assertion Passed: Strict monotonic descending rank ordering verified.")

    print("\nALL PREPROCESSING & VERIFICATION CHECKS PASSED SUCCESSFULLY!")

if __name__ == '__main__':
    run_preprocessing()
