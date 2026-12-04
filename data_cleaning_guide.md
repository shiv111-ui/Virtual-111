# Data Cleaning & Structural Validation Guide
## For CSV/Excel Files - Analysis & Reporting Use Cases

---

## Overview
This guide provides a systematic approach to transforming raw, unstructured CSV/Excel data into a reliable format for analysis and reporting, with special focus on **duplicate detection/removal** and **missing value handling**.

---

## Phase 1: Data Profiling & Assessment

### 1.1 Initial Data Inventory
```python
import pandas as pd

def profile_data(file_path):
    """Generate comprehensive data profile"""
    df = pd.read_excel(file_path) if file_path.endswith('.xlsx') else pd.read_csv(file_path)
    
    profile = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'sample': df.head(10).to_dict()
    }
    return profile, df
```

### 1.2 Column-Level Analysis
For each column, document:
- **Data type** (expected vs actual)
- **Unique value count** (cardinality)
- **Value range** (min, max for numeric; date range for temporal)
- **Top 10 most frequent values**
- **Null pattern** (systematic vs random)

### 1.3 Data Quality Scorecard
| Metric | Target | Actual | Status |
|--------|--------|--------|--------|
| Completeness (non-null %) | > 95% | ___ | ⬜ |
| Uniqueness (no duplicates) | 100% | ___ | ⬜ |
| Consistency (format adherence) | > 98% | ___ | ⬜ |
| Validity (within expected ranges) | > 99% | ___ | ⬜ |

---

## Phase 2: Duplicate Detection & Resolution

### 2.1 Types of Duplicates
| Type | Detection Method | Resolution Strategy |
|------|------------------|---------------------|
| **Exact row duplicates** | `df.duplicated()` | Drop, keep first |
| **Key-based duplicates** | `df.duplicated(subset=['id', 'date'])` | Business rule: latest/most complete |
| **Fuzzy duplicates** | String similarity (Levenshtein, Jaro-Winkler) | Manual review + clustering |
| **Cross-file duplicates** | Hash comparison across sources | Deduplicate at ingestion |

### 2.2 Duplicate Resolution Logic
```python
def resolve_duplicates(df, key_columns, strategy='latest', timestamp_col=None):
    """
    strategy options:
    - 'latest': keep row with most recent timestamp
    - 'most_complete': keep row with fewest nulls
    - 'first': keep first occurrence
    - 'last': keep last occurrence
    - 'custom': apply custom aggregation
    """
    if strategy == 'most_complete':
        df['_completeness'] = df.notna().sum(axis=1)
        df = df.sort_values('_completeness', ascending=False)
    
    elif strategy == 'latest' and timestamp_col:
        df = df.sort_values(timestamp_col, ascending=False)
    
    return df.drop_duplicates(subset=key_columns, keep='first').drop(columns=['_completeness'], errors='ignore')
```

### 2.3 Duplicate Audit Trail
Create a **deduplication log** recording:
- Original duplicate count
- Resolution strategy applied
- Rows removed per key
- Sample of removed rows for verification

---

## Phase 3: Missing Value Treatment

### 3.1 Missing Data Classification
| Pattern | Detection | Implication |
|---------|-----------|-------------|
| **MCAR** (Missing Completely at Random) | Little's test, random distribution | Safe to ignore/delete |
| **MAR** (Missing at Random) | Correlates with observed variables | Model-based imputation |
| **MNAR** (Missing Not at Random) | Correlates with unobserved values | Requires domain knowledge |

### 3.2 Imputation Strategies by Data Type

| Data Type | Primary Method | Fallback | When to Use |
|-----------|----------------|----------|-------------|
| **Numeric (continuous)** | Median (robust) / Mean | KNN, MICE | Normal distribution → mean; skewed → median |
| **Numeric (count)** | Mode / Zero (if meaningful) | Poisson regression | Zero-inflated data |
| **Categorical (nominal)** | Mode | 'Unknown' category | Low cardinality |
| **Categorical (ordinal)** | Median category | Forward/backward fill | Ordered categories |
| **Datetime** | Forward fill / Interpolation | Business day logic | Time series |
| **Text** | 'Not provided' / Empty string | NLP-based | Free text fields |

### 3.3 Advanced Imputation Pipeline
```python
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.experimental import enable_iterative_imputer

def advanced_impute(df, numeric_cols, categorical_cols, method='iterative'):
    """Apply sophisticated imputation preserving relationships"""
    
    # Separate numeric and categorical
    df_num = df[numeric_cols].copy()
    df_cat = df[categorical_cols].copy()
    
    if method == 'iterative':
        # MICE - Multiple Imputation by Chained Equations
        imputer = IterativeImputer(max_iter=10, random_state=42)
        df_num_imputed = pd.DataFrame(
            imputer.fit_transform(df_num),
            columns=numeric_cols,
            index=df.index
        )
    elif method == 'knn':
        imputer = KNNImputer(n_neighbors=5)
        df_num_imputed = pd.DataFrame(
            imputer.fit_transform(df_num),
            columns=numeric_cols,
            index=df.index
        )
    
    # Categorical: mode imputation with 'Unknown' flag
    for col in categorical_cols:
        mode_val = df_cat[col].mode()
        if len(mode_val) > 0:
            df_cat[col] = df_cat[col].fillna(mode_val[0])
        df_cat[col + '_was_missing'] = df[col].isna()
    
    return pd.concat([df_num_imputed, df_cat], axis=1)
```

### 3.4 Missing Value Documentation
For each column with missing values, record:
- **Count & percentage** missing
- **Pattern analysis** (by time, by group, by other columns)
- **Chosen strategy** with justification
- **Sensitivity test** (how results change with different methods)

---

## Phase 4: Format Standardization

### 4.1 Common Format Issues & Fixes

| Field Type | Common Issues | Standardization Approach |
|------------|---------------|--------------------------|
| **Dates** | MM/DD/YYYY vs DD/MM/YYYY, mixed separators | Parse with `dayfirst=True`, output ISO 8601 |
| **Phone** | (555) 123-4567, 555-123-4567, +1-555-123-4567 | E.164 format: +15551234567 |
| **Currency** | $1,234.56, 1234.56, 1,234.56 USD | Numeric: 1234.56; separate currency column |
| **Addresses** | "123 Main St", "123 MAIN STREET" | USPS standardization / geocoding |
| **Emails** | Mixed case, trailing spaces | Lowercase, strip whitespace |
| **IDs** | Leading zeros dropped, mixed alphanumeric | Preserve as string, pad zeros |

### 4.2 Automated Format Detection
```python
def detect_and_standardize(df):
    """Auto-detect and fix common format issues"""
    
    for col in df.columns:
        # Date detection
        if df[col].dtype == 'object':
            sample = df[col].dropna().astype(str).head(100)
            if sample.str.match(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}').mean() > 0.8:
                df[col] = pd.to_datetime(df[col], dayfirst=True, errors='coerce')
            
            # Email detection
            elif sample.str.match(r'.+@.+\..+').mean() > 0.8:
                df[col] = df[col].str.lower().str.strip()
            
            # Phone detection
            elif sample.str.match(r'[\d\s\-\(\)\+]{10,}').mean() > 0.8:
                df[col] = df[col].str.replace(r'\D', '', regex=True)
    
    return df
```

---

## Phase 5: Outlier & Validity Checks

### 5.1 Statistical Outlier Detection
```python
def detect_outliers(df, numeric_cols, method='iqr', threshold=1.5):
    """Identify outliers using multiple methods"""
    outliers = {}
    
    for col in numeric_cols:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            outliers[col] = df[(df[col] < lower) | (df[col] > upper)]
        
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers[col] = df[z_scores > 3]
        
        elif method == 'modified_zscore':
            median = df[col].median()
            mad = (df[col] - median).abs().median()
            modified_z = 0.6745 * (df[col] - median) / mad
            outliers[col] = df[modified_z.abs() > 3.5]
    
    return outliers
```

### 5.2 Business Rule Validation
Create validation rules per column:
```python
validation_rules = {
    'age': {'min': 0, 'max': 120, 'type': 'int'},
    'email': {'pattern': r'^.+@.+\..+$', 'type': 'str'},
    'revenue': {'min': 0, 'type': 'float'},
    'date': {'min': '2020-01-01', 'max': '2026-12-31', 'type': 'datetime'},
    'status': {'allowed': ['active', 'inactive', 'pending'], 'type': 'category'}
}
```

---

## Phase 6: Structural Validation

### 6.1 Schema Validation
```python
from pandera import Column, DataFrameSchema, Check
import pandera as pa

schema = DataFrameSchema({
    "customer_id": Column(str, Check.str_matches(r'^CUST-\d{6}$'), nullable=False),
    "order_date": Column(pa.DateTime, Check.greater_than_or_equal_to("2020-01-01")),
    "amount": Column(float, Check.greater_than(0)),
    "status": Column(str, Check.isin(['pending', 'shipped', 'delivered', 'cancelled'])),
    "email": Column(str, Check.str_matches(r'^.+@.+\..+$'), nullable=True)
})

# Validate
try:
    validated_df = schema.validate(df, lazy=True)
except pa.errors.SchemaErrors as err:
    print(err.failure_cases)
```

### 6.2 Referential Integrity
```python
def check_referential_integrity(df, fk_column, ref_df, ref_column):
    """Verify foreign key relationships"""
    orphaned = df[~df[fk_column].isin(ref_df[ref_column])]
    return {
        'total_rows': len(df),
        'orphaned_rows': len(orphaned),
        'orphaned_samples': orphaned.head(10)
    }
```

### 6.3 Cross-Column Consistency
```python
def check_cross_column_consistency(df):
    """Validate logical relationships between columns"""
    issues = []
    
    # Example: ship_date >= order_date
    if 'order_date' in df.columns and 'ship_date' in df.columns:
        invalid = df[df['ship_date'] < df['order_date']]
        if len(invalid) > 0:
            issues.append(f"ship_date before order_date: {len(invalid)} rows")
    
    # Example: quantity * unit_price ≈ total
    if all(c in df.columns for c in ['quantity', 'unit_price', 'total']):
        calc_total = df['quantity'] * df['unit_price']
        mismatch = df[abs(df['total'] - calc_total) > 0.01]
        if len(mismatch) > 0:
            issues.append(f"total != quantity * unit_price: {len(mismatch)} rows")
    
    return issues
```

---

## Phase 7: Cleaning Pipeline Implementation

### 7.1 Reusable Cleaning Class
```python
class DataCleaner:
    def __init__(self, config_path=None):
        self.config = self.load_config(config_path) if config_path else {}
        self.cleaning_log = []
    
    def clean(self, df):
        """Main cleaning pipeline"""
        original_shape = df.shape
        
        # Step 1: Remove exact duplicates
        df = self.remove_exact_duplicates(df)
        
        # Step 2: Standardize formats
        df = self.standardize_formats(df)
        
        # Step 3: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 4: Resolve key-based duplicates
        df = self.resolve_key_duplicates(df)
        
        # Step 5: Validate & flag outliers
        df = self.validate_and_flag(df)
        
        # Step 6: Final schema validation
        df = self.validate_schema(df)
        
        self.log_summary(original_shape, df.shape)
        return df
    
    def log_step(self, step, details):
        self.cleaning_log.append({
            'step': step,
            'timestamp': pd.Timestamp.now(),
            'details': details
        })
```

### 7.2 Configuration-Driven Cleaning
```yaml
# cleaning_config.yaml
columns:
  customer_id:
    type: string
    required: true
    unique: true
    pattern: "^CUST-\d{6}$"
  
  order_date:
    type: datetime
    required: true
    format: "%Y-%m-%d"
    range: ["2020-01-01", "2026-12-31"]
  
  email:
    type: string
    required: false
    format: email
    standardization: lowercase
  
  revenue:
    type: numeric
    required: true
    min: 0
    imputation: median
  
  status:
    type: category
    required: true
    allowed: ["active", "inactive", "pending"]
    imputation: mode

duplicates:
  key_columns: ["customer_id", "order_date"]
  strategy: "latest"
  timestamp_column: "updated_at"

missing_values:
  numeric_strategy: "median"
  categorical_strategy: "mode"
  flag_missing: true
```

---

## Phase 8: Quality Assurance & Reporting

### 8.1 Data Quality Report Template
```markdown
# Data Quality Report - [Dataset Name] - [Date]

## Executive Summary
- **Source**: [file path / system]
- **Records processed**: [N]
- **Cleaning duration**: [X minutes]
- **Overall quality score**: [X/100]

## Duplicate Analysis
| Metric | Count | Percentage |
|--------|-------|------------|
| Exact duplicates removed | ___ | ___% |
| Key-based duplicates resolved | ___ | ___% |
| Fuzzy duplicates flagged | ___ | ___% |

## Missing Value Treatment
| Column | Missing Count | Missing % | Strategy Applied | Rows Affected |
|--------|--------------|-----------|------------------|---------------|
| column_a | ___ | ___% | median imputation | ___ |
| column_b | ___ | ___% | 'Unknown' category | ___ |

## Outlier Summary
| Column | Method | Outliers Found | Action Taken |
|--------|--------|----------------|--------------|
| revenue | IQR | 47 | Flagged for review |
| age | Z-score | 3 | Capped at 100 |

## Format Standardizations
- Dates: Converted to ISO 8601 (YYYY-MM-DD)
- Phone: Standardized to E.164 format
- Currency: Numeric values extracted, currency codes separated

## Validation Results
- Schema validation: ✅ PASSED / ❌ FAILED (details attached)
- Referential integrity: ✅ PASSED / ❌ FAILED
- Cross-column consistency: X issues found

## Recommendations
1. [Action item 1]
2. [Action item 2]
```

### 8.2 Automated Quality Scoring
```python
def calculate_quality_score(df, original_df):
    """Compute composite data quality score"""
    scores = {}
    
    # Completeness
    scores['completeness'] = (1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
    
    # Uniqueness (on key columns)
    key_cols = ['customer_id', 'order_id']  # configure per dataset
    if all(c in df.columns for c in key_cols):
        scores['uniqueness'] = (1 - df.duplicated(subset=key_cols).sum() / len(df)) * 100
    
    # Validity (schema compliance)
    # ... schema validation pass rate
    
    # Consistency (format adherence)
    # ... format check pass rate
    
    overall = np.mean(list(scores.values()))
    return overall, scores
```

---

## Phase 9: Operational Best Practices

### 9.1 Version Control for Cleaning Logic
- Store cleaning scripts in Git
- Tag versions matching data snapshots
- Document all assumptions in code comments

### 9.2 Reproducibility Checklist
- [ ] Random seeds fixed for imputation
- [ ] Configuration externalized (YAML/JSON)
- [ ] Logging enabled for all transformations
- [ ] Intermediate outputs saved for debugging
- [ ] Unit tests for critical cleaning functions

### 9.3 Monitoring & Alerting
```python
# Data quality metrics to track over time
metrics_to_monitor = {
    'daily_row_count': 'detect pipeline breaks',
    'missing_rate_by_column': 'detect source system issues',
    'duplicate_rate': 'detect ingestion problems',
    'outlier_rate': 'detect data drift',
    'schema_violations': 'detect upstream changes'
}
```

### 9.4 Rollback Strategy
- Keep raw data immutable (never overwrite source)
- Save cleaned outputs with timestamps: `cleaned_2026-12-04_v1.parquet`
- Maintain cleaning logs for audit trail

---

## Quick Reference: Pandas Cleaning Cheatsheet

```python
# Load with dtype hints (prevents inference errors)
df = pd.read_csv('file.csv', dtype={'id': str, 'zip': str}, parse_dates=['date'])

# Missing values
df.isnull().sum()                    # Count per column
df.dropna(subset=['critical_col'])   # Drop rows missing critical data
df.fillna({'col': df['col'].median()}, inplace=True)  # Impute

# Duplicates
df.duplicated().sum()                # Count exact duplicates
df.drop_duplicates(subset=['id'], keep='last')  # Key-based dedup

# Format fixes
df['col'] = df['col'].str.strip().str.lower()  # Text cleanup
df['date'] = pd.to_datetime(df['date'], errors='coerce')  # Date parsing
df['phone'] = df['phone'].str.replace(r'\D', '', regex=True)  # Digits only

# Outliers
Q1, Q3 = df['col'].quantile([0.25, 0.75])
IQR = Q3 - Q1
df = df[(df['col'] >= Q1 - 1.5*IQR) & (df['col'] <= Q3 + 1.5*IQR)]

# Type conversion
df['col'] = pd.to_numeric(df['col'], errors='coerce')  # Safe numeric
df['col'] = df['col'].astype('category')  # Categorical

# Validation
assert df['id'].is_unique, "Duplicate IDs found!"
assert df['email'].str.match(r'.+@.+\..+').all(), "Invalid emails!"
assert (df['amount'] >= 0).all(), "Negative amounts!"
```

---

## Next Steps

1. **Profile your data** using the Phase 1 functions
2. **Configure cleaning rules** in YAML based on your domain
3. **Build the pipeline** incrementally, validating at each step
4. **Generate quality reports** for stakeholder review
5. **Schedule recurring runs** if this is a repeating process

---

*This guide is designed to be adapted to your specific dataset and business context. The code examples use pandas as the primary tool but can be translated to Polars, PySpark, or SQL-based workflows as needed.*