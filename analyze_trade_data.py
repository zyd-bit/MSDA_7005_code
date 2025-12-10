import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for beautiful graphs
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14})

def analyze_trade_data():
    # File paths
    country_data_path = 'ev_components_complete_with_lithium_20251117_172559.csv'
    world_data_path = 'world_totals_20251117_175804.csv'
    output_dir = 'plots'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load data
    print("Loading data...")
    df_country = pd.read_csv(country_data_path)
    df_world = pd.read_csv(world_data_path)

    # Data Cleaning & Preprocessing
    print("Cleaning data...")
    
    # Filter years 2012-2020
    df_country = df_country[(df_country['period'] >= 2012) & (df_country['period'] <= 2020)]
    df_world = df_world[(df_world['period'] >= 2012) & (df_world['period'] <= 2020)]

    # Normalize Country Names
    df_country['reporterDesc'] = df_country['reporterDesc'].replace({'Rep. of Korea': 'South Korea'})
    
    # Filter for Exports only
    # Assuming 'flowDesc' contains 'Export'
    df_country = df_country[df_country['flowDesc'] == 'Export']

    # Select relevant columns for country data
    # cmdCode is the product code
    df_country_subset = df_country[['period', 'reporterDesc', 'cmdCode', 'cmdDesc', 'primaryValue']].copy()
    
    # Aggregate country data (summing up if there are multiple entries per year/product/country, though likely unique)
    df_country_agg = df_country_subset.groupby(['period', 'reporterDesc', 'cmdCode', 'cmdDesc'])['primaryValue'].sum().reset_index()

    # Merge with World Data
    # World data has 'period', 'cmdCode', 'world_product_export'
    df_merged = pd.merge(df_country_agg, df_world[['period', 'cmdCode', 'world_product_export']], on=['period', 'cmdCode'], how='left')

    # Calculate Share
    df_merged['world_share'] = df_merged['primaryValue'] / df_merged['world_product_export']

    # --- Analysis & Plotting ---

    # 1. Total Exports Trend (2012-2020)
    print("Generating Plot 1: Total Exports Trend...")
    plt.figure(figsize=(12, 8))
    df_total_exports = df_merged.groupby(['period', 'reporterDesc'])['primaryValue'].sum().reset_index()
    sns.lineplot(data=df_total_exports, x='period', y='primaryValue', hue='reporterDesc', marker='o', linewidth=3)
    plt.title('Total Exports Trend (2012-2020)')
    plt.ylabel('Export Value (USD)')
    plt.xlabel('Year')
    plt.legend(title='Country')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/total_exports_trend.png', dpi=300)
    plt.close()

    # 2. World Share Trend (Aggregated)
    print("Generating Plot 2: World Share Trend...")
    plt.figure(figsize=(12, 8))
    # Calculate total world exports for these goods per year
    world_total_per_year = df_world.groupby('period')['world_product_export'].sum().reset_index()
    
    # Calculate total country exports per year
    country_total_per_year = df_merged.groupby(['period', 'reporterDesc'])['primaryValue'].sum().reset_index()
    
    # Merge to calculate share of total basket
    share_calc = pd.merge(country_total_per_year, world_total_per_year, on='period')
    share_calc['share_of_world_total'] = share_calc['primaryValue'] / share_calc['world_product_export']
    
    sns.lineplot(data=share_calc, x='period', y='share_of_world_total', hue='reporterDesc', marker='o', linewidth=3)
    plt.title('Share of World Exports for Selected Goods (2012-2020)')
    plt.ylabel('Share of World Total')
    plt.xlabel('Year')
    plt.legend(title='Country')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/world_share_trend.png', dpi=300)
    plt.close()

    # 3. Product Composition (2020)
    print("Generating Plot 3: Product Composition (2020)...")
    df_2020 = df_merged[df_merged['period'] == 2020].copy()
    
    # Shorten product names for display if needed, or use codes. Let's try using cmdDesc but truncated.
    df_2020['short_desc'] = df_2020['cmdDesc'].apply(lambda x: x[:30] + '...' if isinstance(x, str) and len(x) > 30 else x)

    plt.figure(figsize=(14, 10))
    sns.barplot(data=df_2020, x='primaryValue', y='short_desc', hue='reporterDesc', dodge=True)
    plt.title('Export Value by Product (2020)')
    plt.xlabel('Export Value (USD)')
    plt.ylabel('Product')
    plt.legend(title='Country')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/product_composition_2020.png', dpi=300)
    plt.close()

    # 4. Top 3 Goods Evolution
    print("Generating Plot 4: Top 3 Goods Evolution...")
    # Identify top 3 goods for each country based on 2020 value
    countries = df_merged['reporterDesc'].unique()
    
    for country in countries:
        country_data = df_merged[df_merged['reporterDesc'] == country]
        top_3_codes = country_data[country_data['period'] == 2020].nlargest(3, 'primaryValue')['cmdCode'].tolist()
        
        df_top3 = country_data[country_data['cmdCode'].isin(top_3_codes)].copy()
        df_top3['short_desc'] = df_top3['cmdDesc'].apply(lambda x: x[:20] + '...' if isinstance(x, str) and len(x) > 20 else x)

        plt.figure(figsize=(12, 8))
        sns.lineplot(data=df_top3, x='period', y='primaryValue', hue='short_desc', marker='o', linewidth=3)
        plt.title(f'Top 3 Exports Evolution: {country} (2012-2020)')
        plt.ylabel('Export Value (USD)')
        plt.xlabel('Year')
        plt.legend(title='Product')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/top3_evolution_{country.replace(" ", "_").lower()}.png', dpi=300)
        plt.close()

    print("Analysis complete. Plots saved to 'plots/' directory.")
    
    # Return summary stats for the report
    return df_total_exports, share_calc

if __name__ == "__main__":
    analyze_trade_data()
