import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
import os

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 16, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})

def advanced_analysis():
    # File paths
    country_data_path = 'ev_components_complete_with_lithium_20251117_172559.csv'
    world_data_path = 'world_totals_20251117_175804.csv'
    output_dir = 'plots'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- Data Loading & Preprocessing ---
    print("Loading and cleaning data...")
    df_country = pd.read_csv(country_data_path)
    df_world = pd.read_csv(world_data_path)

    # Filter 2012-2020
    df_country = df_country[(df_country['period'] >= 2012) & (df_country['period'] <= 2020)]
    df_world = df_world[(df_world['period'] >= 2012) & (df_world['period'] <= 2020)]

    # Normalize & Filter
    df_country['reporterDesc'] = df_country['reporterDesc'].replace({'Rep. of Korea': 'South Korea'})
    df_country = df_country[df_country['flowDesc'] == 'Export']

    # Select columns
    df_c = df_country[['period', 'reporterDesc', 'cmdCode', 'cmdDesc', 'primaryValue']].copy()
    df_w = df_world[['period', 'cmdCode', 'world_product_export']].copy()

    # Aggregate country data (handle potential duplicates)
    df_c = df_c.groupby(['period', 'reporterDesc', 'cmdCode', 'cmdDesc'])['primaryValue'].sum().reset_index()

    # Tech Tier Mapping
    tech_tiers = {
        850760: 'Tier 1', 850440: 'Tier 1', 853710: 'Tier 1',
        854121: 'Tier 2', 850151: 'Tier 2', 381519: 'Tier 2',
        750210: 'Tier 3', 841459: 'Tier 3', 854130: 'Tier 3', 760110: 'Tier 3'
    }
    df_c['Tier'] = df_c['cmdCode'].map(tech_tiers)

    # --- Phase 1: Specialization Indices ---
    print("Calculating Specialization Indices...")
    
    # Calculate Totals (Universe = Basket of 10 goods)
    # X_i: Country Total Exports in Basket
    country_totals = df_c.groupby(['period', 'reporterDesc'])['primaryValue'].sum().rename('X_i').reset_index()
    
    # X_w: World Total Exports in Basket
    world_totals = df_w.groupby('period')['world_product_export'].sum().rename('X_w').reset_index()
    
    # Merge everything
    df = pd.merge(df_c, df_w, on=['period', 'cmdCode'], how='left')
    df = pd.merge(df, country_totals, on=['period', 'reporterDesc'], how='left')
    df = pd.merge(df, world_totals, on='period', how='left')
    
    # Rename for clarity: X_ij = primaryValue, X_wj = world_product_export
    df.rename(columns={'primaryValue': 'X_ij', 'world_product_export': 'X_wj'}, inplace=True)

    # RCA Calculation: (X_ij / X_i) / (X_wj / X_w)
    df['RCA'] = (df['X_ij'] / df['X_i']) / (df['X_wj'] / df['X_w'])

    # Lafay Index: [(X_ij/X_i) - (X_wj/X_w)] * (X_ij/X_i) * 100
    # Note: Standard Lafay uses trade balance, but here we adapt to export specialization relative to world structure
    df['LFI'] = ((df['X_ij'] / df['X_i']) - (df['X_wj'] / df['X_w'])) * (df['X_ij'] / df['X_i']) * 100

    # --- Phase 2: Bilateral Comparison ---
    print("Performing Bilateral Comparison...")
    
    # Pivot for RSI
    df_pivot = df.pivot_table(index=['period', 'cmdCode', 'cmdDesc'], columns='reporterDesc', values='RCA').reset_index()
    df_pivot['RSI'] = df_pivot['Poland'] / df_pivot['South Korea']
    
    # HHI Concentration
    hhi_data = []
    for (period, country), group in df.groupby(['period', 'reporterDesc']):
        # Share of product in country's basket
        shares = (group['X_ij'] / group['X_i']) ** 2
        hhi = shares.sum()
        hhi_data.append({'period': period, 'reporterDesc': country, 'HHI': hhi})
    df_hhi = pd.DataFrame(hhi_data)

    # Tech Tier Analysis
    df_tier = df.groupby(['period', 'reporterDesc', 'Tier'])['X_ij'].sum().reset_index()
    df_tier_total = df_tier.groupby(['period', 'reporterDesc'])['X_ij'].sum().reset_index()
    df_tier = pd.merge(df_tier, df_tier_total, on=['period', 'reporterDesc'], suffixes=('', '_total'))
    df_tier['Share'] = df_tier['X_ij'] / df_tier['X_ij_total']

    # --- Phase 3: Dynamic Trends & Forecasting ---
    print("Analyzing Trends and Forecasting...")
    
    forecasts = []
    years = np.array(range(2012, 2021)).reshape(-1, 1)
    future_years = np.array(range(2021, 2024)).reshape(-1, 1)
    
    for (country, code), group in df.groupby(['reporterDesc', 'cmdCode']):
        if len(group) < 9: continue # Skip if missing data
        
        # Trend for RCA
        y = group['RCA'].values
        model = LinearRegression()
        model.fit(years, y)
        trend = model.coef_[0]
        r2 = model.score(years, y)
        
        # Forecast
        pred = model.predict(future_years)
        
        # Volatility (Std Dev of residuals)
        residuals = y - model.predict(years)
        volatility = np.std(residuals)
        
        # Structural Break Check (Simple: Max residual > 1.5 std)
        break_detected = np.max(np.abs(residuals)) > 1.5 * volatility if volatility > 0 else False
        
        forecasts.append({
            'reporterDesc': country,
            'cmdCode': code,
            'Trend_Slope': trend,
            'R2': r2,
            'Volatility': volatility,
            'Break_Detected': break_detected,
            'Forecast_2021': pred[0],
            'Forecast_2022': pred[1],
            'Forecast_2023': pred[2]
        })
    
    df_forecast = pd.DataFrame(forecasts)

    # --- Visualizations ---
    
    # --- Visualizations ---
    
    # Define Specific Legend Order and Labels
    ordered_codes = [
        850760, # Lithium-ion batteries
        850440, # Static converters
        853710, # Electric control boards
        854121, # Transistors
        850151, # High-power AC motors
        381519, # Catalysts
        750210, # Unwrought nickel
        841459, # Centrifugal pumps
        854130, # Thyristors
        760110  # Unwrought aluminum
    ]
    
    product_labels = {
        850760: "Lithium-ion batteries",
        850440: "Static converters",
        853710: "Electric control boards",
        854121: "Transistors",
        850151: "High-power AC motors",
        381519: "Catalysts",
        750210: "Unwrought nickel",
        841459: "Centrifugal pumps",
        854130: "Thyristors",
        760110: "Unwrought aluminum"
    }
    
    # Professional Color Palette (Custom Hex Codes for distinction)
    # Using a palette that distinguishes the categories well
    custom_colors = [
        "#E63946", # Red (Batteries - High importance)
        "#457B9D", # Blue (Converters)
        "#1D3557", # Dark Blue (Control boards)
        "#A8DADC", # Light Blue (Transistors)
        "#F4A261", # Orange (Motors)
        "#2A9D8F", # Teal (Catalysts)
        "#6D6875", # Grey/Purple (Nickel)
        "#E9C46A", # Yellow (Pumps)
        "#B5838D", # Pink/Muted (Thyristors)
        "#8D99AE"  # Grey (Aluminum)
    ]
    product_color_map = dict(zip(ordered_codes, custom_colors))
    
    print("Generating Plots...")

    # 1. Product Composition Over Time (Stacked Bar Chart - Absolute Values)
    # Include World Data
    # Prepare World Data DataFrame for plotting
    df_world_plot = df_w.rename(columns={'world_product_export': 'X_ij'})
    df_world_plot['reporterDesc'] = 'World'
    
    # Combine for iteration
    plot_subjects = ['Poland', 'South Korea', 'World']
    
    for subject in plot_subjects:
        if subject == 'World':
            data = df_world_plot
        else:
            data = df[df['reporterDesc'] == subject]
            
        # Pivot and fill NaN
        pivot = data.pivot(index='period', columns='cmdCode', values='X_ij').fillna(0)
        
        # Ensure all columns exist and are in the specific order
        for code in ordered_codes:
            if code not in pivot.columns:
                pivot[code] = 0
        pivot = pivot[ordered_codes]
        
        plt.figure(figsize=(12, 8))
        # Stacked Bar
        pivot.plot(kind='bar', stacked=True, color=[product_color_map[c] for c in pivot.columns], ax=plt.gca(), width=0.8)
        
        plt.title(f'Export Value Composition: {subject} (2012-2020)', fontsize=16, fontweight='bold')
        plt.ylabel('Export Value (USD)', fontsize=14)
        plt.xlabel('Year', fontsize=14)
        
        # Custom Legend with specific order (reversed for stacked bar match if desired, but user asked for specific list order)
        # Usually stacked bars plot bottom-up (first in list is bottom). 
        # Let's keep the legend in the exact order requested by the user.
        handles = [plt.Rectangle((0,0),1,1, color=product_color_map[c]) for c in ordered_codes]
        labels = [product_labels[c] for c in ordered_codes]
        
        plt.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc='upper left', title='Product')
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/composition_abs_evolution_{subject.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 2. Optimized RCA Evolution (Top 5 Only)
    for country in ['Poland', 'South Korea']:
        plt.figure(figsize=(14, 9))
        data = df[df['reporterDesc'] == country]
        
        # Find top 5 products for this country based on 2020 Export Value
        top_5_codes = data[data['period'] == 2020].nlargest(5, 'X_ij')['cmdCode'].tolist()
        
        # Use the consistent palette
        for code in top_5_codes:
            subset = data[data['cmdCode'] == code]
            if not subset.empty:
                plt.plot(subset['period'], subset['RCA'], marker='o', label=product_labels[code],
                         color=product_color_map[code], linewidth=3, alpha=0.9)
        
        plt.title(f'RCA Evolution: {country} (Top 5 Products)', fontsize=16, fontweight='bold')
        plt.axhline(1, color='black', linestyle='--', linewidth=2, label='Neutral Specialization (RCA=1)')
        plt.ylabel('RCA Index', fontsize=14)
        plt.xlabel('Year', fontsize=14)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title='Product')
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/rca_evolution_{country.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 3. Tech Tier Evolution (Stacked Area) - Keeping this as it's useful
    for country in ['Poland', 'South Korea']:
        data = df_tier[df_tier['reporterDesc'] == country]
        pivot = data.pivot(index='period', columns='Tier', values='Share').fillna(0)
        pivot = pivot[['Tier 1', 'Tier 2', 'Tier 3']] # Order
        
        plt.figure(figsize=(10, 6))
        plt.stackplot(pivot.index, pivot.T, labels=pivot.columns, alpha=0.8)
        plt.title(f'Technology Tier Composition: {country}')
        plt.ylabel('Share of Exports')
        plt.legend(loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/tech_tier_evolution_{country.replace(" ", "_").lower()}.png', dpi=300)
        plt.close()

    # 3. HHI Concentration
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_hhi, x='period', y='HHI', hue='reporterDesc', marker='o')
    plt.title('Export Concentration (HHI)')
    plt.axhline(0.15, color='green', linestyle='--', label='Moderate Threshold')
    plt.axhline(0.25, color='red', linestyle='--', label='High Threshold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/hhi_concentration.png', dpi=300)
    plt.close()

    # 4. RSI Heatmap
    # Use user-specified short descriptions
    # Note: product_labels and ordered_codes are already defined above
    df_pivot['short_desc'] = df_pivot['cmdCode'].map(product_labels)
    
    rsi_pivot = df_pivot.pivot(index='short_desc', columns='period', values='RSI')
    
    # Reindex to ensure specific order
    ordered_labels = [product_labels[c] for c in ordered_codes]
    rsi_pivot = rsi_pivot.reindex(ordered_labels)
    
    plt.figure(figsize=(16, 12)) 
    # Heatmap
    sns.heatmap(rsi_pivot, cmap='vlag', center=1, annot=True, fmt='.2f', vmin=0, vmax=3, 
                annot_kws={'size': 14, 'weight': 'bold'})
    
    plt.title('Relative Specialization Index (Poland / Korea)\n(>1 = Poland Advantage, <1 = Korea Advantage)', fontsize=18, fontweight='bold')
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=14, fontweight='bold', rotation=0)
    plt.xlabel('Period', fontsize=16, fontweight='bold')
    plt.ylabel('Product', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/rsi_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    # --- Statistical Validation ---
    print("Running Statistical Tests...")
    
    # T-test for RCA means
    poland_rca = df[df['reporterDesc'] == 'Poland']['RCA']
    korea_rca = df[df['reporterDesc'] == 'South Korea']['RCA']
    t_stat, p_val = stats.ttest_ind(poland_rca, korea_rca, nan_policy='omit')
    
    print(f"T-test (RCA Poland vs Korea): t={t_stat:.3f}, p={p_val:.3f}")

    # Save processed data
    df.to_csv('results/specialization_indices.csv', index=False)
    df_forecast.to_csv('results/forecasts.csv', index=False)
    
    print("Advanced Analysis Complete.")

if __name__ == "__main__":
    advanced_analysis()
