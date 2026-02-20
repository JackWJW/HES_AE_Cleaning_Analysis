############################################
### HES A&E Data Inspection and Cleaning ###
############################################

#######################################################
### Section 1: Importing, Reading in and inspection ###
#######################################################

# Importing Required Libraries

# Importing pandas for data manipulation
import pandas as pd

# Imports for path management
import os
from pathlib import Path

# Making an output directory
TIDIED_PATH = "./HES_Tidied/"
tidied_path = Path(TIDIED_PATH)

os.makedirs(tidied_path)

# Reading in data
DATA_PATH = Path("./artificial_hes_ae_202302_v1_full/artificial_hes_ae_202302_v1_full/artificial_hes_ae_2122.csv") # Path to HES A&E dataset to be cleaned
METADATA_PATH = Path("./HES+TOS+V2.04.xlsx") # Path to the 'Data Dictionary' - essential metadata

HES_df = pd.read_csv(DATA_PATH) # Reading in HES A&E Data to pandas dataframe
HES_metadata = pd.read_excel(METADATA_PATH,sheet_name="HES AE TOS",skiprows=1) # Readining in relevant metadata to dataframe

# Initial data inspection
print("Raw HES A&E Data:")
print(HES_df)

### Important note, datatypes inherited by pandas do not align with data types in metadata ###
print(f"Checking datatypes: \n{HES_df.dtypes.value_counts()}")
print("These datatypes do not align with the metadata document, most columns are strings (and encode categorical information)")
print(f"Datatypes recorded in Metadata:\n {HES_metadata['Format'].value_counts()}")

################################
### Section 2: Fixing DTypes ###
################################

### We need to correct dtype assignment in order to facilitate reasonable handling of missing values ###

# Writing a helper function to collect the correct datatypes based on the metadata
# Based on manual data examination there are a number of columns that only have a general reference in the metadata.
# Such columns have been dealt with explicitly
# Some columns e.g. PROVDIST are numeric but have format listed as "String" in the metadata. Will have to explicitly deal with.

def access_type(col, format_str):
    # Converting everything to lower case for simplicity
    format_str = str(format_str).lower()
    col = str(col).lower()

    # Seperating out the different data types in the metadata reference
    if col in ["provdist", "sitedist"]: # Deal with these columns explicitly
        return 'numeric'
    
    elif 'date' in format_str: # Dates
        return 'date'
    
    elif 'time' in format_str: # Times
        return 'time'
    
    elif 'number' in format_str or 'decimal' in format_str: # Numeric
        return 'numeric'
    
    elif col.startswith(('diag', 'invest', 'treat')): ### Managing columns that don't have specific references in the metadata ###
        return 'category'
    
    elif 'string' in format_str: # Strings -> Categories
        return 'category'
    else:
        return 'object' # Leaving other entires as object
    
# Mapping the correct datatypes in a new summary dataframe that we can access later
format_map = dict(zip(HES_metadata['Field'], HES_metadata['Format'])) # Building the map between 'Field' (Column in HES data) and 'Format' (what will be dtype) from the metadata

NA_summary_df = pd.DataFrame({"Column":HES_df.columns}) # Building the summary dataframe starting with a Columns Column. This will allow us to map correct dtypes to correct columns

NA_summary_df["Format"] = NA_summary_df["Column"].map(format_map) # Using the format map to get the 'Format' values from the metadata aligned to Columns.

NA_summary_df["True_dtype"] = NA_summary_df.apply(lambda x: access_type(x.Column, x.Format), axis=1) # Using the helper function to collect the correct dtypes

# Populating summary dataframe with other relevant information
NA_summary_df['Current_Dtype'] = HES_df.dtypes.values # Uncorrected dtype
NA_summary_df['NA_Count'] = HES_df.isna().sum().values # NA count for each column
NA_summary_df['NA_Prop'] = NA_summary_df['NA_Count'] / len(HES_df) # proportion of NAs in each column

print(f"\nChecking the distribution of 'true dtypes' in the summary dataframe: {NA_summary_df['True_dtype'].value_counts()}")

print(f"\nSummary Dataframe describing datatypes and missing values:\n {NA_summary_df.sort_values(by='NA_Prop',ascending=False)}")
print(f"\nFor better clarity we can examine the summary table without 100% NA columns: \n {NA_summary_df[NA_summary_df['NA_Prop'] < 1].sort_values(by='NA_Prop', ascending=False)}")

### We now have to actually assign the new dtypes to the HES dataframe ###

# Defining the columns associated with different categories focusing on numeric and categorical columns
numeric_cols = NA_summary_df[NA_summary_df["True_dtype"] == "numeric"]["Column"].to_list() # Collecting numeric columns/fields from the summary dataframe
categorical_cols = NA_summary_df[NA_summary_df["True_dtype"] == "category"]["Column"].to_list() # Collecting categorical columns/fields from the summary dataframe

HES_df[numeric_cols] = HES_df[numeric_cols].apply(pd.to_numeric,errors='coerce') # We convert the numeric columns to numeric explicitly, ensuring to coerce errors so we cvan handle NaNs
HES_df[categorical_cols] = HES_df[categorical_cols].astype(str).astype('category') # Convert all expected categorical columns to categorical

# Checking the updated dtypes
print(f"Updated dtypes in the HES A&E dataframe: \n{HES_df.dtypes.astype(str).value_counts()}")

##########################################
### Section 3: Handling missing values ###
##########################################

# The first and simplest step is to drop columns where all values are missing
dropped_df = HES_df.dropna(axis=1, how="all").copy()

# As we have now gathered categorical columns based on the metadata, rather then dropping we can fill categorical NaNs with "Unknown"
cat_cols = dropped_df.select_dtypes(include=['category']).columns # Collecting categorical columns

# We can iterate over the categorical columns here such that we can check if "Unknown" is already present in the categories before creating a new "Unknown" category
for col in cat_cols:
    if "Unknown" not in dropped_df[col].cat.categories: # Checking if Unknown is already present as a category
        dropped_df[col] = dropped_df[col].cat.add_categories("Unknown") # Adding unknown as a category
    
    # Filling categorical column NAs with "Unknown"
    dropped_df[col] = dropped_df[col].fillna("Unknown")

# Checking the remaining NAs in Categorical columns
print(f"Checking the Remaining NAs in Categorical Columns: {dropped_df[cat_cols].isna().sum().sum()}")

### We have now done the bulk missing value processing as most columns were categorical ###

# We now need to identify and explicitly handle the remaining problematic columns
# Identifying the remaining columns containing NA values
remaining_NA_cols = dropped_df.columns[dropped_df.isna().any()].tolist()
print(f"Remaining columns carrying NA values: {remaining_NA_cols}")

# We can also check the counts across those columns:
print(f" Checking the NA counts across remaining NA columns: \n{dropped_df[remaining_NA_cols].isna().sum()}")

### In principle it would be possible to calculate the missing arrival ages based on date of birth, but this information isn't available in the synthetic dataset ###

# We can check the column descriptions from the metadata to get more insight
col_descriptions = HES_metadata[HES_metadata["Field"].isin(remaining_NA_cols)][["Field","Description"]] # Generating a small dataframe of columns and their descriptions

# Printing the columns and their descriptions
for col in remaining_NA_cols:
    print(f"For the column:{col}, The description is: {col_descriptions[col_descriptions['Field'] == col]['Description'].values}")

# We can make decisions based on the column descriptions as follows:
# 1. By inspecting the Values column of the metadata we can see that ARRIVALAGE_CALC deals with ages <1 correctly, whereas ARRIVALAGE does not. We keep _CALC and drop the base age.
# 2. As we can't calculate ages based on DOB and it is oly 8500 rows out of 1000000, in this instance we can drop rows with NAs here. Alternatives could be filling NAs with -1 and have a reference column.
# 3. The INITDUR column only has 11 missing values, in this circumstance we could just drop these rows. Alternatively we could again fill with -1 and have a reference column.
# 4. Rank_Order describes the relationship to another dataset, this column is also > 700,000 NAs, we can drop this column.

final_df = dropped_df.drop(columns=["RANK_ORDER","ARRIVALAGE"]) # Dropping the AGE_CALC column and the Rank_order column
final_df = final_df.dropna().copy() # Dropping rows for remaining NAs
final_df = final_df.drop_duplicates() # Dropping duplicates
print(f"The cleaned dataframe has {len(final_df)} rows, this is a loss of {len(HES_df) - len(final_df)} rows.")
print(f"Final cleaned dataframe NA count:{final_df.isna().sum().sum()}")

# Saving the results dataframes
print("Saving Data pathology summary")
NA_summary_df.to_csv(tidied_path.joinpath("./HES_AE_Data_Pathology.csv"),index=False) # Saving the original dataframe analysis
print("Data Pathology Summary Saved")

print("\nSaving Tidied Dataframe to csv and parquet to preserve datatypes")
final_df.to_parquet(tidied_path.joinpath("./cleaned_artificial_hes_ae_2122.parquet"), index=False) # Saving a parquet to preserve types
final_df.to_csv(tidied_path.joinpath("./cleaned_artificial_hes_ae_2122.csv"), index=False) # Saving a csv for simplicity
print("\nDataframes Saved")

