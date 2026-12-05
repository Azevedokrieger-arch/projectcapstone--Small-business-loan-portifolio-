# Imports of libraries
import os 
import matplotlib.pyplot as plt
import pandas as pd 
print("Connecting to the document database")

# Connection to the database
datafile = pd.read_csv("./data/capstone_finance.csv")
raw_data = len(datafile)
# print(raw_data)
# print(datafile.head())
print("Data file loaded successfully")

os.makedirs("./data", exist_ok=True) 
print("Directory created successfully")

# Database cleaning and preprocessing
datafile.columns = datafile.columns.str.strip().str.lower().str.replace(' ', '_')
print("Cleaned the column names by removing spaces and converting to lowercase")
datafile = datafile.drop_duplicates()
print("Removed duplicate rows from the data file")
datafile['application_date'] = pd.to_datetime(datafile['application_date'], format='mixed', errors='coerce')
print("Converted the application_date column to datetime format")
for money_col in ['loan_amount', 'profit']:
    datafile[money_col] = (
        datafile[money_col].str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float, errors='ignore')
    )
print("Converted the loan_amount and profit columns to numeric format")
datafile['industry'] = (
    datafile['industry']
    .str.strip()
    .str.lower()
    .str.title()
    .replace({"Resturants": "Restaurants", "Constrction": "Construction"})
)
print("Cleaned the industry by converting title to lowercase and fixing the words 'Resturants' and 'Constrction'")

datafile['employees'] = datafile['employees'].replace(9999, float('nan'))
print("Replaced the value 9999 in the employees column with NaN")

datafile['region'] = datafile['region'].fillna('Unknown')
print("Filled the missing values in the region column with 'Unknown'")

datafile['is_default'] = datafile['loan_status'] == 'Default'
print("Created the is_default column based on loan_status")

datafile['score_group'] = pd.cut(
    datafile['credit_score'],
    bins = [0, 669, 739, 850],
    labels = ['Low(0-669)', 'Medium(670-739)', 'High(740-850)'],
)
print("Created the score_group column based on credit_score")

# Data analysis and visualization

print("Whenever the credit score is low, owners cause greater losses?")
default_by_score = datafile.groupby('score_group', observed=True)['is_default'].mean()*100
print("Answer for question 1:", default_by_score.round(1))

print("Creating the bar chart for default rates by credit score group")

plt.figure(figsize=(8, 5))
bars = plt.bar(default_by_score.index, default_by_score, color=['#48ff00', '#b0b0b0', '#b0b0b0'])
plt.axhline(y=default_by_score.mean(), color='black', linestyle='--', label='Average Default Rate')
plt.title('Low credit score, cause greater losses')     
plt.xlabel('Credit group of each owner')
plt.ylabel('Loans that are not paid off (%)')
plt.legend()
plt.tight_layout()
plt.savefig('./charts/low_credit_score_cause_greater_losses.png')
plt.show()

print("Which sectors causes greater losses?")
default_by_industry = (datafile.groupby('industry')['is_default'].mean()*100).sort_values()   
print("Answer for question 2:", default_by_industry.round(1))

print("Creating the bar chart for default rates by industry")
colors = ['#b0b0b0']*len(default_by_industry)
colors[-1] = "#FF0505"  

plt.figure(figsize=(8, 5))
plt.barh(default_by_industry.index, default_by_industry.values, color=colors)
plt.axvline(x=default_by_industry.mean(), color='black', linestyle='--', label='Average Default Rate')
plt.title('Which sectors causes greater losses?')
plt.xlabel('Loans that are not paid off (%)')
plt.ylabel('Industry')
plt.legend()
plt.tight_layout()
plt.savefig('./charts/which_sectors_causes_greater_losses.png')
plt.show()

print("Which regions causes greater profit?")

profit_by_region = (datafile.groupby('region')['profit'].sum()/1_000).sort_values()
colors = ["#f80000" if value < 0 else "#48ff00" for value in profit_by_region]
print("Answer for question 3:", profit_by_region.round(2))
plt.figure(figsize=(8, 5))
plt.barh(profit_by_region.index, profit_by_region.values, color=colors)
plt.axvline(x=profit_by_region.mean(), color='black', linestyle='--', label='Average Profit')
plt.title('Which regions causes greater profit?')
plt.xlabel('Total Profit (in thousands)')
plt.ylabel('Region')
plt.tight_layout()
plt.savefig('./charts/which_regions_causes_greater_profit.png')
plt.show()


# Conclusion and save the model 
datafile.to_csv("./data/cleaned_capstone_finance.csv", index=False) 
